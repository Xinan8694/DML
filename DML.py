"""Single-file merged YOLO DML capture -> infer -> control loop & built-in config UI.

Usage:
    python yolo_dml.py [options]           # Run capture/infer/control loop + embedded Insert menu
    python yolo_dml.py --ui [ui-options]   # Open the standalone config.json panel
"""
from __future__ import annotations

import argparse
import atexit
from collections import deque
import ctypes
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Optional

_UI_MODE = __name__ == "__main__" and "--ui" in sys.argv[1:]
if not _UI_MODE:
    import cv2
    import numpy as np
    import onnxruntime as ort

# ==============================================================================
# CONFIG (from config.py)
# ==============================================================================

# ======================== USER TUNING DEFAULTS ========================
# Defaults used when config.json does not exist or misses a key.
# Prefer editing settings via the built-in Insert menu (saves to config.json).
IMGSZ = 416
CROP = 640

AIM_DEFAULTS = {
    # 0 = detect/preview only
    "enabled": 1,
    "fps": 120,          # inference/capture target; 0 = uncapped inference
    "conf": 0.5,

    # HK1: LMB (FOV 13.5%, Sens 3.0, Gain 2.80, Hitbox 20%)
    "hk1": 1,
    "hk1_fov": 13.5,     # % of center-to-corner radius
    "hk1_sens": 3.0,     # px per count
    "hk1_gain": 2.8,     # position-loop gain (0.05..3.0)
    "hk1_aimh": 20,      # aim point, % from box top

    # HK2: RMB (FOV 18.0%, Sens 3.0, Gain 2.80, Hitbox 20%)
    "hk2": 2,
    "hk2_fov": 18.0,
    "hk2_sens": 3.0,
    "hk2_gain": 2.8,
    "hk2_aimh": 20,

    # HK3: M5 (FOV 100.0%, Sens 1.0, Gain 3.00, Hitbox 11%)
    "hk3": 6,
    "hk3_fov": 100.0,
    "hk3_sens": 1.0,
    "hk3_gain": 3.0,
    "hk3_aimh": 11,

    "tau": 1,            # ms; larger = slower/steadier
    "speed": 8000,       # px/s cap
    "t_act": 15.0,       # ms command->photon; 0 = legacy t_land
    "pause": 0.0,        # ms after kill
    "log_s": 10,         # s between [log] reports
}
AIM = dict(AIM_DEFAULTS)

CONFIG_FILENAME = "config.json"

# ======================== INTERNAL CONSTANTS ========================
CAPTURE_FPS_FALLBACK = 240  # fps=0 means uncapped inference, not 1 FPS
CAPTURE_FPS_MAX = 360
QUIT_KEYS = (27,)


def capture_target(fps: int) -> int:
    v = int(fps)
    if v <= 0:
        return CAPTURE_FPS_FALLBACK
    return min(CAPTURE_FPS_MAX, v)


def detection_confidence(conf: float, lock_hysteresis: bool = True) -> float:
    # Keep 0.1 of detector headroom for the aim lock's hysteresis.
    return max(0.05, conf - 0.1) if lock_hysteresis else conf


def validate_aim_settings(s: dict) -> None:
    def num(key: str, lo: float, hi: float) -> float:
        try:
            v = float(s[key])
        except KeyError as e:
            raise ValueError(f"missing AIM[{key!r}]") from e
        except (TypeError, ValueError) as e:
            raise ValueError(f"AIM[{key!r}] must be numeric, got {s[key]!r}") from e
        if not math.isfinite(v):
            raise ValueError(f"AIM[{key!r}] must be finite, got {s[key]!r}")
        if not lo <= v <= hi:
            raise ValueError(f"AIM[{key!r}] must be in [{lo:g}, {hi:g}], got {v:g}")
        return v

    enabled = num("enabled", 0, 1)
    if int(enabled) != enabled:
        raise ValueError("AIM['enabled'] must be 0 or 1")
    fps = num("fps", 0, 360)
    if int(fps) != fps:
        raise ValueError("AIM['fps'] must be an integer in [0, 360]")
    num("conf", 0.05, 0.95)
    for key in ("hk1", "hk2", "hk3"):
        vk = num(key, 0, 254)
        if int(vk) != vk:
            raise ValueError(f"AIM[{key!r}] must be an integer VK code in [0, 254]")
    for prefix in ("hk1", "hk2", "hk3"):
        num(f"{prefix}_sens", 0.2, 20.0)
        num(f"{prefix}_gain", 0.05, 3.0)
        num(f"{prefix}_aimh", 0.0, 100.0)
        num(f"{prefix}_fov", 1.0, 100.0)
    num("tau", 1.0, 100.0)
    num("speed", 0.0, 30000.0)
    num("t_act", 0.0, 1000.0)
    num("pause", 0.0, 1000.0)
    num("log_s", 0.0, 60.0)


def load_aim_settings(path: Path, create_if_missing: bool = False) -> dict:
    """Load settings from config.json merged over AIM_DEFAULTS."""
    merged = dict(AIM_DEFAULTS)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path.name} root must be a JSON object")
        for k in AIM_DEFAULTS:
            if k in data:
                merged[k] = data[k]
        for gk in ("hk1_gain", "hk2_gain", "hk3_gain"):
            if isinstance(merged.get(gk), (int, float)) and merged[gk] > 3.0:
                merged[gk] = 3.0
    elif create_if_missing:
        save_aim_settings(path, merged)
    validate_aim_settings(merged)
    return merged


def save_aim_settings(path: Path, settings: dict) -> None:
    """Validate and atomically persist settings to config.json."""
    clean = {k: settings[k] for k in AIM_DEFAULTS if k in settings}
    validate_aim_settings(clean)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_args(here: Path) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(here / CONFIG_FILENAME),
                   help="path to config.json (created by the built-in --ui panel)")
    p.add_argument("--ui", action="store_true",
                   help="open the standalone config.json panel")
    p.add_argument("--no-menu", action="store_true",
                   help="disable the built-in Insert-toggled config menu")
    p.add_argument("--model", default=str(here / "416_fp16.onnx"))
    p.add_argument("--names", default=str(here / "classes.txt"))
    p.add_argument("--device", type=int, default=0, help="GPU id (DML)")
    p.add_argument("--conf", type=float, default=None,
                   help="override AIM['conf']; default comes from config.json / defaults")
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--cls", type=int, default=1, help="-1 = all classes")
    p.add_argument("--monitor", type=int, default=0)
    p.add_argument("--crop", type=int, default=CROP)
    p.add_argument("--fps", type=int, default=None,
                   help="override AIM['fps']; default comes from config.json / defaults")
    p.add_argument("--show", action="store_true",
                   help="enable preview window (default off; Ctrl+C to quit)")
    p.add_argument("--preview-fps", type=int, default=0,
                   help="preview refresh cap; 0 follows capture target (default); "
                        "actual rate is limited by synchronous inference")
    priority = p.add_mutually_exclusive_group()
    priority.add_argument("--high-priority", dest="high_priority", action="store_true",
                          help="HIGH CPU process priority (opt-in; can starve the game)")
    priority.add_argument("--normal-priority", dest="high_priority", action="store_false",
                          help="NORMAL CPU priority (default; smoother game)")
    p.set_defaults(high_priority=False)
    p.add_argument("--no-topmost", action="store_true")
    p.add_argument("--target-process", default="",
                   help="only inject while this foreground process is active; "
                        "empty = any foreground window (keeps cursor-hidden/geometry/not-self checks)")
    p.add_argument("--target-title", default="",
                   help="substring required in the foreground window title")
    p.add_argument("--target-class", default="",
                   help="substring required in the foreground window class")
    p.add_argument("--no-foreground-check", action="store_true",
                   help="disable the foreground-window gate (not recommended)")
    aim_mode = p.add_mutually_exclusive_group()
    aim_mode.add_argument("--no-aim", action="store_true",
                          help="never arm the aim (pure detection benchmark)")
    aim_mode.add_argument("--observe-only", action="store_true",
                          help="keep hotkey target selection and raw marker, "
                               "but never inject mouse movement")
    return p.parse_args()

# ==============================================================================
# WINDOWS PLATFORM & INPUT (from platform_win.py)
# ==============================================================================

def enable_hires_timer() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            atexit.register(lambda: ctypes.windll.winmm.timeEndPeriod(1))
        except Exception:
            pass


def ensure_admin(entry_script: Path) -> None:
    if sys.platform != "win32":
        return

    try:
        if ctypes.windll.shell32.IsUserAnAdmin():
            return
    except Exception:
        return

    script = str(entry_script.resolve())
    params = subprocess.list2cmdline([script, *sys.argv[1:]])

    from ctypes import wintypes
    shell_execute = ctypes.windll.shell32.ShellExecuteW
    shell_execute.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR,
                              wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int]
    shell_execute.restype = ctypes.c_void_p
    result = shell_execute(
        None,
        "runas",
        sys.executable,
        params,
        str(entry_script.resolve().parent),
        1,
    )

    if not result or result <= 32:
        raise SystemExit(f"请求管理员权限失败，错误代码: {result}")

    raise SystemExit(0)


def set_sched_priorities(high_priority: bool = True) -> None:
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        priority = 0x00000080 if high_priority else 0x00000020
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), priority):
            print("[sched] SetPriorityClass returned failure")
        else:
            print(f"[sched] process priority: {'high' if high_priority else 'normal'}")
    except Exception as e:
        print(f"[sched] SetPriorityClass failed: {e!r}")


class Win32Input:
    """Thin Win32 wrapper for async key state polling and relative mouse SendInput."""

    def __init__(self):
        self.ok = False
        self._INPUT = None
        self._sendinput = None
        self._key_state = None
        self._input_packet = None
        self._input_ptr = None
        self._input_size = 0
        if sys.platform != "win32":
            return
        try:
            u32 = ctypes.windll.user32
            u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            u32.GetAsyncKeyState.restype = ctypes.c_short

            class MOUSEINPUT(ctypes.Structure):
                _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long),
                            ("mouseData", ctypes.c_ulong),
                            ("dwFlags", ctypes.c_ulong),
                            ("time", ctypes.c_ulong),
                            ("dwExtraInfo", ctypes.c_size_t)]

            class INPUT(ctypes.Structure):
                class _U(ctypes.Union):
                    _fields_ = [("mi", MOUSEINPUT)]
                _anonymous_ = ("_u",)
                _fields_ = [("type", ctypes.c_ulong), ("_u", _U)]

            u32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
            u32.SendInput.restype = ctypes.c_uint
            self._INPUT = INPUT
            self._sendinput = u32.SendInput
            self._key_state = u32.GetAsyncKeyState
            self.ok = True
        except Exception:
            self.ok = False

    def is_key_down(self, vk: int) -> bool:
        if not self.ok or not vk:
            return False
        return bool(self._key_state(vk) & 0x8000)

    def send_relative_move(self, dx: int, dy: int) -> int:
        if not self.ok:
            return 0
        if self._input_packet is None:
            self._input_packet = self._INPUT()
            self._input_packet.type = 0
            self._input_packet.mi.dwFlags = 0x0001
            self._input_ptr = ctypes.byref(self._input_packet)
            self._input_size = ctypes.sizeof(self._input_packet)
        self._input_packet.mi.dx = dx
        self._input_packet.mi.dy = dy
        return int(self._sendinput(1, self._input_ptr, self._input_size))


class ForegroundGate:
    CURSOR_SHOWING = 0x00000001
    TH32CS_SNAPPROCESS = 0x00000002

    def __init__(self, process: str = "", title: str = "", box=None,
                 enabled: bool = True, class_name: str = ""):
        self.process = (process or "").strip().lower()
        self.title = (title or "").strip().lower()
        self.class_name = (class_name or "").strip().lower()
        self.box = box
        self._requested = bool(enabled)
        self.enabled = False
        self._init_error = ""
        self._hwnd = None
        self._pid = 0
        self._name = ""
        self._warned = False
        self._cursor_warned = False
        self._cursor_state: Optional[bool] = None
        if not self._requested:
            return
        if sys.platform != "win32":
            self._init_error = "Win32 APIs are unavailable on this platform"
            return
        try:
            from ctypes import wintypes
            self._wintypes = wintypes
            u32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32

            class PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260),
                ]

            class CURSORINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("flags", wintypes.DWORD),
                    ("hCursor", wintypes.HANDLE),
                    ("ptScreenPos", wintypes.POINT),
                ]

            self._PROCESSENTRY32W = PROCESSENTRY32W
            self._CURSORINFO = CURSORINFO
            u32.GetForegroundWindow.argtypes = []
            u32.GetForegroundWindow.restype = wintypes.HWND
            u32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            u32.GetWindowThreadProcessId.restype = wintypes.DWORD
            u32.GetWindowTextW.argtypes = [
                wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            u32.GetWindowTextW.restype = ctypes.c_int
            u32.GetClassNameW.argtypes = [
                wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            u32.GetClassNameW.restype = ctypes.c_int
            u32.GetWindowRect.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            u32.GetWindowRect.restype = wintypes.BOOL
            u32.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]
            u32.GetCursorInfo.restype = wintypes.BOOL

            k32.CreateToolhelp32Snapshot.argtypes = [
                wintypes.DWORD, wintypes.DWORD]
            k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k32.Process32FirstW.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
            k32.Process32FirstW.restype = wintypes.BOOL
            k32.Process32NextW.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
            k32.Process32NextW.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            self._u32, self._k32 = u32, k32
            self._invalid_handle = ctypes.c_void_p(-1).value
            self._rect = wintypes.RECT()
            self._cursor_info = CURSORINFO()
            self._cursor_info.cbSize = ctypes.sizeof(CURSORINFO)
            self._title_buf = ctypes.create_unicode_buffer(512)
            self._class_buf = ctypes.create_unicode_buffer(256)
            self._win_ok = False
            self._win_check_ts = 0.0
            self.enabled = True
        except Exception as e:
            # Do not silently turn a requested safety gate into an allow-all gate.
            self._init_error = str(e)
            self.enabled = False
            print(f"[aim] foreground gate init failed; injection blocked: {e}")

    def describe(self) -> str:
        if not self._requested:
            return "disabled (explicit)"
        if not self.enabled:
            detail = f": {self._init_error}" if self._init_error else ""
            return f"unavailable; fail-closed{detail}"
        checks = []
        if self.process:
            checks.append(f"process={self.process}")
        if self.title:
            checks.append(f"title={self.title!r}")
        if self.class_name:
            checks.append(f"class={self.class_name!r}")
        if self.box is not None:
            checks.append("capture-center-in-window")
        checks.append("cursor-hidden")
        return "; ".join(checks) if checks else "enabled; cursor-hidden"

    def _process_name(self, hwnd) -> tuple[int, str]:
        """Map a window PID to its image name without opening the target process."""
        wintypes = self._wintypes
        pid = wintypes.DWORD()
        thread_id = self._u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not thread_id or not pid.value:
            return 0, ""
        if not self.process:
            return pid.value, ""

        snapshot = self._k32.CreateToolhelp32Snapshot(self.TH32CS_SNAPPROCESS, 0)
        if not snapshot or snapshot == self._invalid_handle:
            return pid.value, ""
        try:
            entry = self._PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(entry)
            if not self._k32.Process32FirstW(snapshot, ctypes.byref(entry)):
                return pid.value, ""
            while True:
                if int(entry.th32ProcessID) == int(pid.value):
                    return pid.value, str(entry.szExeFile)
                if not self._k32.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
            return pid.value, ""
        finally:
            self._k32.CloseHandle(snapshot)

    def _cursor_visible(self) -> Optional[bool]:
        self._cursor_info.cbSize = ctypes.sizeof(self._cursor_info)
        if not self._u32.GetCursorInfo(ctypes.byref(self._cursor_info)):
            return None
        return bool(self._cursor_info.flags & self.CURSOR_SHOWING)

    def allow(self) -> bool:
        # Only an explicit user opt-out bypasses the gate. Initialization/API
        # failures stay fail-closed.
        if not self._requested:
            return True
        if not self.enabled:
            return False
        hwnd = self._u32.GetForegroundWindow()
        if not hwnd:
            return False
        now = time.perf_counter()
        hwnd_changed = (hwnd != self._hwnd)
        if hwnd_changed:
            self._hwnd = hwnd
            self._pid, self._name = self._process_name(hwnd)
        if not self._pid or self._pid == os.getpid():
            return False

        if hwnd_changed or (now - self._win_check_ts >= 0.1):
            self._win_check_ts = now
            ok = True
            if self.process:
                if not self._name:
                    if not self._warned:
                        print("[aim] foreground process lookup failed; injection blocked "
                              "(use --no-foreground-check to disable)")
                        self._warned = True
                    ok = False
                elif self.process not in self._name.lower():
                    ok = False
            if ok and self.title:
                self._u32.GetWindowTextW(hwnd, self._title_buf, len(self._title_buf))
                if self.title not in self._title_buf.value.lower():
                    ok = False
            if ok and self.class_name:
                self._u32.GetClassNameW(hwnd, self._class_buf, len(self._class_buf))
                if self.class_name not in self._class_buf.value.lower():
                    ok = False
            if ok and self.box is not None:
                l, t, w, h = self.box
                cx, cy = l + w // 2, t + h // 2
                if not self._u32.GetWindowRect(hwnd, ctypes.byref(self._rect)):
                    ok = False
                elif not (self._rect.left <= cx < self._rect.right
                          and self._rect.top <= cy < self._rect.bottom):
                    ok = False
            self._win_ok = ok
        if not self._win_ok:
            return False

        cursor_visible = self._cursor_visible()
        if cursor_visible is None:
            if not self._cursor_warned:
                print("[aim] cursor-state query failed; injection blocked")
                self._cursor_warned = True
            self._cursor_state = None
            return False
        self._cursor_warned = False
        if cursor_visible:
            if self._cursor_state is not True:
                print("[aim] system cursor visible; injection blocked")
            self._cursor_state = True
            return False
        if self._cursor_state is True:
            print("[aim] system cursor hidden; foreground gate resumed")
        self._cursor_state = False
        return True


def find_highgui_hwnds(win: str, visible_only: bool = True) -> list:
    if sys.platform != "win32":
        return []
    try:
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        cands = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def enum_cb(hwnd, _):
            if visible_only and not u32.IsWindowVisible(hwnd):
                return True
            tb = ctypes.create_unicode_buffer(256)
            u32.GetWindowTextW(hwnd, tb, 256)
            if tb.value == win or (win and win in tb.value):
                pid = wintypes.DWORD()
                u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == os.getpid():
                    cb_ = ctypes.create_unicode_buffer(64)
                    u32.GetClassNameW(hwnd, cb_, 64)
                    cands.append((hwnd, tb.value, cb_.value))
            return True

        # 64-bit-safe Win32 signatures.
        u32.EnumWindows.argtypes = [type(enum_cb), wintypes.LPARAM]
        u32.EnumWindows.restype = wintypes.BOOL
        u32.IsWindowVisible.argtypes = [wintypes.HWND]
        u32.IsWindowVisible.restype = wintypes.BOOL
        u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        u32.GetWindowTextW.restype = ctypes.c_int
        u32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        u32.GetClassNameW.restype = ctypes.c_int
        u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u32.GetWindowThreadProcessId.restype = wintypes.DWORD
        u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u32.FindWindowW.restype = wintypes.HWND
        u32.EnumWindows(enum_cb, 0)
        if not cands:
            h = u32.FindWindowW("Main HighGUI class", None)
            if h:
                pid = wintypes.DWORD()
                u32.GetWindowThreadProcessId(h, ctypes.byref(pid))
                if pid.value == os.getpid():
                    cands.append((h, win, "Main HighGUI class"))
        return cands
    except Exception:
        return []


def set_dark_titlebar(win: str) -> bool:
    if sys.platform != "win32":
        return False
    cands = find_highgui_hwnds(win, visible_only=False)
    if not cands:
        return False
    try:
        from ctypes import wintypes
        dwm = ctypes.windll.dwmapi
        dwm.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD,
                                              ctypes.c_void_p, wintypes.DWORD]
        dwm.DwmSetWindowAttribute.restype = ctypes.c_long
        hwnd = cands[0][0]
        for attr in (20, 19):
            val = wintypes.BOOL(True)
            if dwm.DwmSetWindowAttribute(
                    hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)) == 0:
                return True
        return False
    except Exception:
        return False


def set_topmost(win: str) -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "non-Windows, skipped"
    try:
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        GWL_EXSTYLE, WS_EX_TOPMOST = -20, 0x00000008
        SWP_NOSIZE, SWP_NOMOVE = 0x0001, 0x0002
        SWP_SHOWWINDOW, SWP_NOACTIVATE = 0x0040, 0x0010
        HWND_TOPMOST = wintypes.HWND(-1)
        # Set only this process's preview window Z-order. No input-queue
        # attachment or activation is needed for SetWindowPos.
        u32.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        u32.SetWindowPos.restype = wintypes.BOOL
        u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        u32.GetWindowLongW.restype = ctypes.c_long
        u32.GetWindowRect.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        u32.GetWindowRect.restype = wintypes.BOOL
        cands = find_highgui_hwnds(win)
        if not cands:
            return False, f"no HighGUI window matching title {win!r}"
        hwnd, title, _cls = sorted(cands, key=lambda c: (c[1] != win,))[0]
        if u32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOPMOST:
            return True, f"already topmost (hwnd=0x{hwnd & 0xFFFFFFFFFFFF:X})"
        flags = SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_SHOWWINDOW
        if not u32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags):
            return False, f"SetWindowPos failed (title='{title}')"
        if not (u32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOPMOST):
            return False, f"SetWindowPos ineffective (title='{title}')"
        rect = wintypes.RECT()
        u32.GetWindowRect(hwnd, ctypes.byref(rect))
        return True, f"hwnd=0x{hwnd & 0xFFFFFFFFFFFF:X} ({rect.right - rect.left}x{rect.bottom - rect.top})"
    except Exception as e:
        return False, f"exception: {e}"

# ==============================================================================
# TELEMETRY (from telemetry.py)
# ==============================================================================

def ema(prev: float, x: float, a: float = 0.12) -> float:
    return x if prev == 0.0 else prev * (1.0 - a) + x * a


def p50p95(values) -> tuple[float, float]:
    v = sorted(values)
    if not v:
        return 0.0, 0.0
    m = len(v)
    return v[m // 2], v[min(m - 1, int(m * 0.95))]


class LoopStats:
    """One telemetry report per active log_s; postGrab is a lower bound."""

    def __init__(self, now: float, enabled: bool = True):
        self._enabled = bool(enabled)
        self._active_start = now
        self._active_s = 0.0
        self._idle = False
        self._n_new = 0
        self._gap = deque(maxlen=10000)
        self._grab = deque(maxlen=10000)
        self._queue_age = deque(maxlen=10000)
        self._post_grab = deque(maxlen=10000)
        self._frame_age = deque(maxlen=10000)

    def set_enabled(self, enabled: bool, now: float) -> None:
        flag = bool(enabled)
        if flag == self._enabled:
            return
        self._enabled = flag
        self._active_start = now
        self._active_s = 0.0
        self._idle = False
        self._n_new = 0
        self._gap.clear()
        self._grab.clear()
        self._queue_age.clear()
        self._post_grab.clear()
        self._frame_age.clear()

    def enter_idle(self, now: float) -> None:
        if not self._enabled or self._idle:
            return
        self._active_s += max(0.0, now - self._active_start)
        self._idle = True

    def exit_idle(self, now: float) -> None:
        if not self._enabled or not self._idle:
            return
        self._active_start = now
        self._idle = False

    def _active_elapsed(self, now: float) -> float:
        if self._idle:
            return self._active_s
        return self._active_s + max(0.0, now - self._active_start)

    def on_grab(self, ms: float, new_frame: bool) -> None:
        if not self._enabled:
            return
        # Only record latency for successful frame grabs so timeout polls do
        # not skew grab p50/p95 relative to postGrab and frameAge.
        if new_frame:
            self._grab.append(ms)
            self._n_new += 1

    def on_queue_age(self, ms: float) -> None:
        if self._enabled:
            self._queue_age.append(ms)

    def on_gap(self, ms: float) -> None:
        if self._enabled:
            self._gap.append(ms)

    def on_post_grab(self, ms: float) -> None:
        if self._enabled:
            self._post_grab.append(ms)

    def on_frame_age(self, ms: float) -> None:
        if self._enabled:
            self._frame_age.append(ms)

    def report_if_due(self, now: float, log_s: float, fps_cap: int, det,
                      aim=None, ts_mode: str = "") -> None:
        if not self._enabled or log_s <= 0:
            return
        el = self._active_elapsed(now)
        if el < log_s:
            return
        self._active_s = 0.0
        self._active_start = now
        cf = self._n_new / max(1e-6, el)
        inf_str = ""
        run_busy_ms = 0.0
        if det.prof:
            st = det.prof_take()
            if st["run"]:
                run_busy_ms = st["run_ms"]
                cols = []
                for k, v in (("pre", st["pre"]), ("run", st["run"]), ("dec", st["dec"])):
                    m = len(v)
                    cols.append(f"{k} {v[m // 2]:.2f}/{v[min(m - 1, int(m * 0.95))]:.2f}")
                inf_str = "  " + "  ".join(cols)

        timing_str = ""
        if self._grab or self._gap or self._post_grab or self._frame_age:
            if self._gap:
                gap50, gap95 = p50p95(self._gap)
                gap_part = f"gap {gap50:.2f}/{gap95:.2f}ms"
            else:
                gap_part = "gap -/-"
            grab50, grab95 = p50p95(self._grab)
            q50, q95 = p50p95(self._queue_age)
            age50, age95 = p50p95(self._post_grab)
            frame_age50, frame_age95 = p50p95(self._frame_age)
            duty = 100.0 * run_busy_ms / max(1.0, el * 1000.0)
            if ts_mode == "provider":
                age_label = "frameAge(provider)"
            elif ts_mode:
                age_label = f"readAge({ts_mode})"
            else:
                age_label = "frameAge/readAge"
            timing_str = (f"[tim] {gap_part}"
                          f"  grab {grab50:.2f}/{grab95:.2f}ms"
                          f"  qAge {q50:.2f}/{q95:.2f}ms"
                          f"  postGrab {age50:.2f}/{age95:.2f}ms"
                          f"  {age_label} {frame_age50:.2f}/{frame_age95:.2f}ms"
                          f"  runDuty {duty:.0f}%")
        if cf > 0:
            _tgt = f"/{fps_cap}" if fps_cap > 0 else ""
            head = f"[log] fps {cf:.0f}{_tgt}{inf_str}"
            print(head)
            if timing_str:
                print(timing_str)
            if aim is not None:
                st = aim.stats_take()
                if st["n"]:
                    print(f"[aim] t_act {st['t_act']:.1f}  t_obs {st['t_obs']:.1f} ms"
                          f"  |e| {st['e']:.2f} px  cmd {st['cmd']:.2f} cnt/f"
                          f"  n {st['n']}")
        self._n_new = 0
        self._gap.clear()
        self._grab.clear()
        self._queue_age.clear()
        self._post_grab.clear()
        self._frame_age.clear()

# ==============================================================================
# MOTION ESTIMATION (from motion.py)
# ==============================================================================

class Hk2Motion:
    """Screen-space velocity + Smith predictor; sens/timing are estimates."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev = None
        self.prev_t = None
        self.prev_frame_ts = None
        self.velocity = (0.0, 0.0)
        self._motion_pos = (0.0, 0.0)
        self._motion_samples: list[tuple[float, float, float]] = []
        self._out_velocity = (0.0, 0.0)
        self._change_dir = [0, 0]
        self._change_count = [0, 0]
        self._change_since = [0.0, 0.0]
        self._fast_until = [0.0, 0.0]
        self._adaptive_ready_at = 0.0
        self._change_armed = [False, False]
        self._quiet_since: list[float | None] = [None, None]
        self._next_fast_at = [0.0, 0.0]

    @property
    def sample_count(self) -> int:
        return len(self._motion_samples)

    def reset_output(self) -> None:
        # Reset profile-specific output smoothing without discarding target velocity.
        self._out_velocity = (0.0, 0.0)

    def _response_tau(self, axis: int, observed: float, estimated: float, now: float) -> float:
        delta = observed - estimated
        if now < self._adaptive_ready_at:
            self._change_armed[axis] = False
            self._quiet_since[axis] = None
        else:
            quiet = abs(delta) <= max(60.0, 0.15 * abs(estimated))
            if quiet:
                if self._quiet_since[axis] is None:
                    self._quiet_since[axis] = now
                elif now - self._quiet_since[axis] >= 0.050 and now >= self._next_fast_at[axis]:
                    self._change_armed[axis] = True
            else:
                self._quiet_since[axis] = None
        strong = (self._change_armed[axis]
                  and max(abs(observed), abs(estimated)) >= 240.0
                  and abs(delta) >= max(200.0, 0.60 * abs(estimated)))
        if strong:
            direction = 1 if delta > 0.0 else -1
            if direction == self._change_dir[axis]:
                self._change_count[axis] += 1
            else:
                self._change_dir[axis] = direction
                self._change_count[axis] = 1
                self._change_since[axis] = now
            if self._change_count[axis] >= 2 and now - self._change_since[axis] >= 0.006:
                self._fast_until[axis] = now + 0.020
                self._next_fast_at[axis] = now + 0.180
                self._change_armed[axis] = False
                self._quiet_since[axis] = None
        else:
            self._change_dir[axis] = 0
            self._change_count[axis] = 0
        return 0.016 if now < self._fast_until[axis] else 0.028

    @staticmethod
    def _smooth01(value: float) -> float:
        t = min(1.0, max(0.0, value))
        return t * t * (3.0 - 2.0 * t)

    def move(self, point, track_point, center, landed_px, flying_px,
             now: float, frame_ts: float, dt: float, age: float,
             sens: float, gain: float, tau: float, max_speed: float,
             adaptive: bool = False) -> tuple[float, float]:
        # dt controls output smoothing; frame_ts controls observation velocity.
        dt = min(0.033, max(0.0001, dt))
        obs_dt = (0.0 if self.prev_frame_ts is None
                  else frame_ts - self.prev_frame_ts)
        vx, vy = self.velocity
        if self.prev is not None and 0.001 <= obs_dt <= 0.060:
            dx = track_point[0] - self.prev[0] + landed_px[0]
            dy = track_point[1] - self.prev[1] + landed_px[1]
            wx, wy = self._motion_pos[0] + dx, self._motion_pos[1] + dy
            self._motion_pos = (wx, wy)
            samples = self._motion_samples
            samples.append((frame_ts, wx, wy))
            while len(samples) > 2 and frame_ts - samples[1][0] >= 0.024:
                samples.pop(0)
            if len(samples) > 32:
                del samples[:-32]
            n = len(samples)
            mt = sum(p[0] - frame_ts for p in samples) / n
            mx = sum(p[1] - wx for p in samples) / n
            my = sum(p[2] - wy for p in samples) / n
            den = sum((p[0] - frame_ts - mt) ** 2 for p in samples)
            if den > 1e-9:
                ox = sum((p[0] - frame_ts - mt) * (p[1] - wx - mx)
                         for p in samples) / den
                oy = sum((p[0] - frame_ts - mt) * (p[2] - wy - my)
                         for p in samples) / den
            else:
                ox, oy = dx / obs_dt, dy / obs_dt
            # Target screen-space velocity is independent of the control-step
            # interval and mouse sensitivity; bound it in physical px/s.
            vmax = 3000.0
            if max_speed > 0:
                vmax = min(vmax, 0.75 * max_speed)
            speed = math.hypot(ox, oy)
            if speed > vmax:
                ox, oy = ox * vmax / speed, oy * vmax / speed
            if adaptive:
                tx = self._response_tau(0, ox, vx, now)
                ty = self._response_tau(1, oy, vy, now)
                ax = -math.expm1(-obs_dt / tx)
                ay = -math.expm1(-obs_dt / ty)
            else:
                ax = ay = -math.expm1(-obs_dt / 0.028)
            vx += ax * (ox - vx)
            vy += ay * (oy - vy)
        else:
            vx = vy = 0.0
            self._motion_pos = (float(track_point[0]), float(track_point[1]))
            self._motion_samples = [(frame_ts, *self._motion_pos)]
            self._out_velocity = (0.0, 0.0)
            self._change_dir = [0, 0]
            self._change_count = [0, 0]
            self._change_since = [0.0, 0.0]
            self._fast_until = [0.0, 0.0]
            self._adaptive_ready_at = now + 0.120
            self._change_armed = [False, False]
            self._quiet_since = [None, None]
            self._next_fast_at = [0.0, 0.0]
        self.prev, self.prev_t, self.prev_frame_ts = track_point, now, frame_ts
        self.velocity = (vx, vy)

        # Lead compensates observation age + command latency.
        horizon = min(0.040, max(0.0, age))

        def gated_velocity(error: float, velocity: float) -> float:
            if abs(velocity) < 1e-9:
                return 0.0
            along = error if velocity > 0.0 else -error
            weight = self._smooth01((along + 2.6) / 2.5)
            return velocity * weight

        ux = gated_velocity(point[0] - center[0], vx)
        uy = gated_velocity(point[1] - center[1], vy)
        lx, ly = ux * horizon, uy * horizon
        lead = math.hypot(lx, ly)
        if lead > 24.0:
            lx, ly = lx * 24.0 / lead, ly * 24.0 / lead
        ex = point[0] - center[0] + lx - flying_px[0]
        ey = point[1] - center[1] + ly - flying_px[1]
        tc = max(0.030, 4.8 * tau / max(gain, 0.001))
        k = -math.expm1(-dt / tc)
        sx, sy = 0.8 * ux * dt + k * ex, 0.8 * uy * dt + k * ey
        moving = self._smooth01((math.hypot(vx, vy) - 5.0) / 25.0)
        position = self._smooth01((math.hypot(ex, ey) - 0.3) / 1.0)
        settle = moving + (1.0 - moving) * position
        sx *= settle
        sy *= settle
        cap = min(60.0, 40.0 * sens,
                  max_speed * dt if max_speed > 0 else 1e9)
        length = math.hypot(sx, sy)
        if length > cap:
            sx, sy = sx * cap / length, sy * cap / length
        distance = math.hypot(ex, ey)
        output_tc = 0.006 + 0.004 * (1.0 - self._smooth01((distance - 8.0) / 24.0))
        ovx, ovy = self._out_velocity
        desired_vx, desired_vy = sx / dt, sy / dt
        output_a = -math.expm1(-dt / output_tc)
        ax = (-math.expm1(-dt / min(output_tc, 0.006))
              if adaptive and now < self._fast_until[0] else output_a)
        ay = (-math.expm1(-dt / min(output_tc, 0.006))
              if adaptive and now < self._fast_until[1] else output_a)
        ovx += ax * (desired_vx - ovx)
        ovy += ay * (desired_vy - ovy)
        sx, sy = ovx * dt, ovy * dt
        length = math.hypot(sx, sy)
        if length > cap:
            sx, sy = sx * cap / length, sy * cap / length
        if settle <= 0.0 and math.hypot(sx, sy) < 0.03:
            sx = sy = 0.0
        self._out_velocity = (sx / dt, sy / dt)
        return sx / sens, sy / sens

# ==============================================================================
# ONNX DETECTOR (from detector.py)
# ==============================================================================

if not _UI_MODE:
    EMPTY_DECODE = (
        np.zeros((0, 4), np.float32),
        np.zeros((0,), np.float32),
        np.zeros((0,), np.int32),
        np.zeros((0, 4), np.float32),
    )
    EMPTY_RESULT = EMPTY_DECODE[:3]
else:
    EMPTY_DECODE = None
    EMPTY_RESULT = None


def providers(device: int = 0) -> list:
    # DML only; fail fast instead of silently running on CPU.
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise SystemExit(
            "DML not found - this Windows pipeline needs the DirectML package: "
            "pip install onnxruntime-directml (avoid conflicting onnxruntime wheels)"
        )
    return [("DmlExecutionProvider", {"device_id": device}),
            "CPUExecutionProvider"]


def ep_tag(ep: str, device: int) -> str:
    return f"DML:{device}" if ep.startswith("Dml") else "CPU"


def load_names(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _nms(boxes_xywh, scores, classes, conf_thr, iou_thr, single_cls):
    if boxes_xywh.shape[0] == 0:
        return np.zeros((0,), np.int64)
    # cv2 NMS expects top-left xywh.
    rects = np.column_stack([boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5,
                             boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5,
                             boxes_xywh[:, 2], boxes_xywh[:, 3]])
    if single_cls:
        return np.asarray(cv2.dnn.NMSBoxes(rects, scores, conf_thr, iou_thr),
                          np.int64).reshape(-1)
    keep: list = []
    for c in np.unique(classes):
        m = classes == c
        idx = np.asarray(cv2.dnn.NMSBoxes(rects[m], scores[m], conf_thr, iou_thr),
                         np.int64).reshape(-1)
        if idx.size:
            keep.append(np.flatnonzero(m)[idx])
    return np.concatenate(keep) if keep else np.zeros((0,), np.int64)


class YOLOOnnx:
    def __init__(self, model: str, device: int = 0, conf: float = 0.25,
                 iou: float = 0.45, keep_cls: Optional[int] = 1):
        self.conf, self.iou, self.keep_cls = conf, iou, keep_cls

        self._blob = np.empty((1, 3, IMGSZ, IMGSZ), np.float32)
        self._scale = np.float32(1.0 / 255.0)
        self._resized = np.empty((IMGSZ, IMGSZ, 3), np.uint8)
        self._planes = [np.empty((IMGSZ, IMGSZ), np.uint8) for _ in range(3)]
        self._box_scale = None
        self._box_shape = None
        self._layout: Optional[str] = None  # "nms" | "raw" | "raw_t"
        self.prof = False
        self._p: dict = {k: deque(maxlen=4096) for k in ("pre", "run", "dec")}
        self._run_ms = 0.0

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_mem_pattern = False
        so.log_severity_level = 3
        self.session = ort.InferenceSession(model, so, providers=providers(device))
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]
        ep = self.session.get_providers()[0]
        self.ep_tag = ep_tag(ep, device)
        warmup = self.session.run(
            self.outputs, {self.input: np.zeros((1, 3, IMGSZ, IMGSZ), np.float32)}
        )[0]
        if warmup.size:
            self._detect_layout(warmup)

    def infer(self, bgr):
        prof = self.prof
        t0 = time.perf_counter() if prof else 0.0
        h, w = bgr.shape[:2]
        if h == IMGSZ and w == IMGSZ:
            r = bgr
        else:
            cv2.resize(bgr, (IMGSZ, IMGSZ), dst=self._resized, interpolation=cv2.INTER_LINEAR)
            r = self._resized
        cv2.split(r, mv=self._planes)
        b, g, rr = self._planes
        blob = self._blob
        np.multiply(rr, self._scale, out=blob[0, 0])
        np.multiply(g, self._scale, out=blob[0, 1])
        np.multiply(b, self._scale, out=blob[0, 2])
        t1 = time.perf_counter() if prof else 0.0
        pred = self.session.run(self.outputs, {self.input: blob})[0]
        t2 = time.perf_counter() if prof else 0.0
        boxes, scores, classes = self._decode(pred)
        if boxes.size:
            if self._box_shape != (w, h):
                self._box_shape = (w, h)
                self._box_scale = np.array([w / IMGSZ, h / IMGSZ,
                                            w / IMGSZ, h / IMGSZ], np.float32)
            boxes *= self._box_scale
        if prof:
            p = self._p
            run_ms = (t2 - t1) * 1e3
            self._run_ms += run_ms
            p["pre"].append((t1 - t0) * 1e3)
            p["run"].append(run_ms)
            p["dec"].append((time.perf_counter() - t2) * 1e3)
        return boxes, scores, classes

    def prof_take(self) -> dict:
        out = {k: sorted(v) for k, v in self._p.items()}
        out["run_ms"] = self._run_ms
        self._run_ms = 0.0
        for v in self._p.values():
            v.clear()
        return out

    def _detect_layout(self, pred) -> str:
        p = np.squeeze(pred)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        elif p.ndim != 2:
            raise ValueError(f"Expected one detection matrix, got shape {p.shape}")

        def is_nms(a):
            if a.shape[1] != 6 or a.shape[0] > 400:
                return False
            last = a[:, -1]
            return bool(last.max() < 100 and np.allclose(last, np.round(last)))

        if is_nms(p):
            self._layout = "nms"
        elif p.shape[0] != 1 and p.shape[0] < p.shape[1]:
            pt = p.T
            self._layout = "nms" if is_nms(pt) else "raw_t"
        else:
            self._layout = "raw"
        return self._layout

    def _decode(self, pred):
        if pred.size == 0:
            return EMPTY_RESULT
        layout = self._layout or self._detect_layout(pred)
        pred = np.squeeze(pred)
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        if layout == "raw_t":
            pred = pred.T

        if layout == "nms":
            scores = pred[:, 4].astype(np.float32, copy=False)
            m = scores >= self.conf
            if self.keep_cls is not None:
                classes = np.round(pred[:, 5]).astype(np.int32)
                m &= (classes == self.keep_cls)
            else:
                classes = np.round(pred[:, 5]).astype(np.int32)
            if not m.any():
                return EMPTY_RESULT
            boxes = np.ascontiguousarray(pred[m, :4], dtype=np.float32)
            return boxes, scores[m], classes[m]

        # raw YOLO output: [N, 4 + num_classes]
        if self.keep_cls is not None and (4 + self.keep_cls) < pred.shape[1]:
            scores = pred[:, 4 + self.keep_cls]
            m = scores >= self.conf
            if not m.any():
                return EMPTY_RESULT
            xywh = pred[m, :4]
            scores = scores[m].astype(np.float32, copy=False)
            classes = np.full(scores.shape, self.keep_cls, dtype=np.int32)
        else:
            cls = pred[:, 4:]
            scores = cls.max(1)
            m = scores >= self.conf
            if not m.any():
                return EMPTY_RESULT
            xywh = pred[m, :4]
            scores = scores[m].astype(np.float32, copy=False)
            classes = cls[m].argmax(1).astype(np.int32)
            if self.keep_cls is not None:
                cm = classes == self.keep_cls
                if not cm.any():
                    return EMPTY_RESULT
                xywh, scores, classes = xywh[cm], scores[cm], classes[cm]

        idx = _nms(xywh, scores, classes, self.conf, self.iou,
                   single_cls=self.keep_cls is not None)
        if not idx.size:
            return EMPTY_RESULT
        xywh = xywh[idx]
        boxes = np.empty_like(xywh, dtype=np.float32)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] * 0.5
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] * 0.5
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] * 0.5
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] * 0.5
        return boxes, scores[idx], classes[idx]

# ==============================================================================
# SCREEN CAPTURE (from capture.py)
# ==============================================================================

@dataclass
class CaptureCfg:
    monitor: int = 0
    crop: int = CROP
    fps: int = 120


class ScreenCapture:
    """DXGI producer -> newest-frame queue; MSS fallback on failure.

    Uses a provider presentation timestamp when available; otherwise a user-mode
    read timestamp.
    """

    def __init__(self, cfg: CaptureCfg):
        self.cfg = cfg
        self._cam = None
        self._cam_name: Optional[str] = None
        self._mss = None
        self._capture_fps = capture_target(cfg.fps)
        self._monitor_origin = (0, 0)
        self.box = self._center_box(cfg.monitor, cfg.crop)
        l, t, w, h = self.box
        ox, oy = self._monitor_origin
        self._region = (l - ox, t - oy, l - ox + w, t - oy + h)
        self._frames: queue.Queue = queue.Queue(maxsize=1)
        self._reader_stop = threading.Event()
        self._active_gate = threading.Event()
        self._active_gate.set()
        self._reader_state_lock = threading.Lock()
        self._reader_generation = 0
        self._timestamp_arg_supported: Optional[bool] = None
        self.timestamp_mode = "user-read"
        self._reader: Optional[threading.Thread] = None
        self._dead = threading.Event()
        self._switch_lock = threading.Lock()
        # Back off when the provider reports no new frame. At 100 FPS this is 2 ms.
        self._reader_backoff = max(0.0004, min(0.002, 0.25 / max(60, self._capture_fps)))
        # Prefer DXcam when present because newer releases can provide the
        # DXGI presentation timestamp; fall back to BetterCam for compatibility.
        if self._start_dxgi("dxcam", self._region) or self._start_dxgi("bettercam", self._region):
            self._start_reader()
            return
        self._start_mss()

    @property
    def capture_fps(self) -> int:
        return self._capture_fps

    @property
    def cam_name(self) -> Optional[str]:
        return self._cam_name

    @property
    def is_mss(self) -> bool:
        return self._mss is not None

    def _start_mss(self) -> None:
        import mss
        self._mss = mss.MSS()
        self.timestamp_mode = "mss-read"
        l, t, w, h = self.box
        self._mss_box = {"left": l, "top": t, "width": w, "height": h}
        print("[capture] using MSS fallback (synchronous; no independent capture-FPS producer)")

    def _center_box(self, monitor: int, crop: int) -> tuple[int, int, int, int]:
        try:
            import mss
            with mss.MSS() as sct:
                m = sct.monitors[monitor + 1]
                self._monitor_origin = (m["left"], m["top"])
                side = min(crop, m["width"], m["height"])
                return (m["left"] + (m["width"] - side) // 2,
                        m["top"] + (m["height"] - side) // 2, side, side)
        except Exception:
            side = min(crop, 1920, 1080)
            return ((1920 - side) // 2, (1080 - side) // 2, side, side)

    def _start_dxgi(self, name: str, region: tuple[int, int, int, int]) -> bool:
        cam = None
        try:
            cam = __import__(name).create(output_idx=self.cfg.monitor,
                                          output_color="BGR", max_buffer_len=2)
            cam.start(region=region, target_fps=self._capture_fps)
            self._cam = cam
            self._cam_name = name
            print(f"[capture] using {name}; target {self._capture_fps} FPS")
            return True
        except Exception as e:
            if cam is not None:
                self._stop_cam(cam)
            print(f"[capture] {name} startup failed: {e}")
            return False

    def _start_reader(self) -> None:
        self._reader_stop.clear()
        self._dead.clear()
        self._active_gate.set()
        self._reader = threading.Thread(target=self._read_frames,
                                        name="capture-reader", daemon=True)
        self._reader.start()

    def _drain_frames(self) -> None:
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                return

    def _get_latest_frame(self, cam):
        """Use provider frame timestamps when the installed API supports them."""
        if self._timestamp_arg_supported is not False:
            try:
                result = cam.get_latest_frame(with_timestamp=True)
            except TypeError:
                # Older BetterCam/DXcam APIs do not accept this keyword.
                self._timestamp_arg_supported = False
            else:
                if result is None:
                    return None, None
                if isinstance(result, tuple) and len(result) == 2:
                    self._timestamp_arg_supported = True
                    return result[0], result[1]
                # Some versions may accept but ignore the keyword.
                self._timestamp_arg_supported = False
                return result, None
        return cam.get_latest_frame(), None

    def set_idle(self, idle: bool) -> None:
        # Invalidate an in-progress provider read as well as any queued frame.
        # The generation check in _read_frames prevents a late result from being
        # published after an idle/resume transition.
        with self._reader_state_lock:
            self._reader_generation += 1
            if idle:
                self._active_gate.clear()
            else:
                self._active_gate.set()
            self._drain_frames()

    def _read_frames(self) -> None:
        while not self._reader_stop.is_set():
            # Wait indefinitely while idle; close/fallback sets the gate to wake us.
            self._active_gate.wait()
            if self._reader_stop.is_set():
                return
            with self._reader_state_lock:
                if not self._active_gate.is_set() or self._reader_stop.is_set():
                    continue
                generation = self._reader_generation
                cam = self._cam
            if cam is None:
                return
            try:
                frame, provider_ts = self._get_latest_frame(cam)
                read_ts = time.perf_counter()
            except Exception as e:
                if not self._reader_stop.is_set():
                    print(f"[capture] reader stopped: {e}")
                    self._dead.set()
                return
            if frame is None:
                # The default non-video API is expected to wait for/return only
                # new frames. Back off as a guard for versions that return None.
                self._reader_stop.wait(self._reader_backoff)
                continue

            # Prefer a provider timestamp when it appears to share the local
            # monotonic clock domain; otherwise use the best user-mode timestamp.
            frame_ts = read_ts
            if provider_ts is not None:
                try:
                    candidate_ts = float(provider_ts)
                    source_age = read_ts - candidate_ts
                    if (math.isfinite(candidate_ts) and candidate_ts > 0.0
                            and -0.001 <= source_age <= 5.0):
                        frame_ts = candidate_ts
                        if self.timestamp_mode != "provider":
                            print("[capture] provider frame timestamps enabled")
                        self.timestamp_mode = "provider"
                    else:
                        self.timestamp_mode = "user-read"
                except (TypeError, ValueError, OverflowError):
                    self.timestamp_mode = "user-read"
            else:
                self.timestamp_mode = "user-read"

            with self._reader_state_lock:
                if (self._reader_stop.is_set() or not self._active_gate.is_set()
                        or generation != self._reader_generation):
                    continue
                self._drain_frames()
                try:
                    self._frames.put_nowait((frame, frame_ts))
                except queue.Full:
                    pass

    def _producer_alive(self) -> bool:
        cam = self._cam
        if cam is None:
            return False
        if getattr(cam, "is_capturing", True) is False:
            return False
        for attr in ("_BetterCam__thread", "_thread"):
            thread = getattr(cam, attr, None)
            if thread is not None:
                return thread.is_alive()
        return True

    @staticmethod
    def _stop_cam(cam) -> None:
        for fn in ("stop", "release"):
            try:
                getattr(cam, fn)()
            except Exception:
                pass

    def set_fps(self, fps: int) -> None:
        self.cfg.fps = int(fps)

    def grab(self, timeout: float = 0.002) -> tuple[Optional[np.ndarray], float]:
        if self._mss is not None:
            raw = np.asarray(self._mss.grab(self._mss_box))
            # Timestamp immediately after the synchronous capture, before conversion.
            frame_ts = time.perf_counter()
            self.timestamp_mode = "mss-read"
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), frame_ts
        try:
            return self._frames.get(timeout=timeout)
        except queue.Empty:
            if self._dead.is_set() or not self._producer_alive():
                self._fallback_to_mss()
            return None, 0.0

    def _fallback_to_mss(self) -> None:
        with self._switch_lock:
            if self._mss is not None:
                return
            print("[capture] DXGI producer stopped; falling back to MSS")
            with self._reader_state_lock:
                self._reader_generation += 1
                self._reader_stop.set()
                self._active_gate.set()
                self._drain_frames()
                cam = self._cam
                self._cam = self._cam_name = None
            if cam is not None:
                threading.Thread(target=self._stop_cam, args=(cam,),
                                 name="capture-stop", daemon=True).start()
            self._start_mss()

    def close(self) -> None:
        with self._reader_state_lock:
            self._reader_generation += 1
            self._reader_stop.set()
            # Wake a reader blocked on the idle gate so it can observe stop.
            self._active_gate.set()
            cam = self._cam
            self._cam = self._cam_name = None
            self._drain_frames()
        if cam is not None:
            stopper = threading.Thread(target=self._stop_cam, args=(cam,),
                                       name="capture-stop", daemon=True)
            stopper.start()
            stopper.join(timeout=1.0)
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
            self._mss = None
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=1.0)
        self._reader = None

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *a) -> None:
        self.close()

# ==============================================================================
# AIM CONTROLLER (from controller.py)
# ==============================================================================

class AimAssist:
    T_KILL = 0.100

    def __init__(self, input_backend: Optional[Win32Input] = None):
        self.enabled = True
        self.observe_only = False
        self.tau = float(AIM_DEFAULTS["tau"]) / 1000.0
        self.max_speed = float(AIM_DEFAULTS["speed"])
        self._profiles = (
            (float(AIM_DEFAULTS["hk1_sens"]), float(AIM_DEFAULTS["hk1_gain"]),
             float(AIM_DEFAULTS["hk1_aimh"]) / 100.0,
             float(AIM_DEFAULTS["hk1_fov"])),
            (float(AIM_DEFAULTS["hk2_sens"]), float(AIM_DEFAULTS["hk2_gain"]),
             float(AIM_DEFAULTS["hk2_aimh"]) / 100.0,
             float(AIM_DEFAULTS["hk2_fov"])),
            (float(AIM_DEFAULTS["hk3_sens"]), float(AIM_DEFAULTS["hk3_gain"]),
             float(AIM_DEFAULTS["hk3_aimh"]) / 100.0,
             float(AIM_DEFAULTS["hk3_fov"])),
        )
        self._active_profile = 0
        self.sens, self.gain, self.aim_h, self.fov = self._profiles[0]
        self.pause_s = float(AIM_DEFAULTS["pause"]) / 1000.0
        # t_act: command->photon; t_obs: source/read-to-step age; t_land: legacy fallback.
        self.t_land = 0.022
        self.t_act_ms = float(AIM_DEFAULTS["t_act"])
        self.t_act = (self.t_act_ms / 1000.0 if self.t_act_ms > 0.0
                      else self.t_land)
        self.t_obs = 0.0
        self.log_s = float(AIM_DEFAULTS["log_s"])
        self.hotkeys = (int(float(AIM_DEFAULTS["hk1"])),
                        int(float(AIM_DEFAULTS["hk2"])),
                        int(float(AIM_DEFAULTS["hk3"])))

        self._input = input_backend if input_backend is not None else Win32Input()
        self.ok = bool(self._input.ok)
        self.armed = False
        self.n_obj = self.n_tgt = self.n_fov = 0
        self._lock = None
        self._debug_raw = None
        self._lock_ctr = None
        self._ctr = None
        self._box_size = (0.0, 0.0)
        self._obs_ctr = None
        self._obs_frame_ts = None
        self._obs_box_size = (0.0, 0.0)
        self._landed_since_obs = [0.0, 0.0]
        self._assoc_match = False
        self._assoc_strength = None
        self._assoc_distance = None
        self._dt = 0.016
        self.nominal_dt = 1.0 / 120.0
        self._t_seen = 0.0
        self._res = (0.0, 0.0)
        self._idle_cmds = 0
        self._err_sum = 0.0
        self._err_n = 0
        self._cmd_sum = 0.0
        self._cmd_n = 0
        self._t_obs_sum = 0.0
        self._t_act_sum = 0.0
        self._t_last = None
        self._cool_until = 0.0
        # In-flight moves in pixels, converted at send time.
        self._sent: list = []
        self._fly_x = self._fly_y = 0.0
        self._si_bad = 0
        self._hk2_motion = Hk2Motion()
        self.fg = None

    @property
    def debug_raw(self):
        return self._debug_raw

    @staticmethod
    def apply_settings(a: "AimAssist", s: dict) -> None:
        validate_aim_settings(s)
        a.enabled = bool(int(float(s.get("enabled", 1))))
        a.tau = max(1e-3, float(s["tau"])) / 1000.0
        a.max_speed = max(0.0, float(s["speed"]))
        a.pause_s = max(0.0, float(s["pause"])) / 1000.0
        a.t_act_ms = max(0.0, float(s["t_act"]))
        a.t_act = (a.t_act_ms / 1000.0 if a.t_act_ms > 0.0
                   else a.t_land)
        a.t_obs = 0.0
        a.log_s = float(s["log_s"])

        def vk(key: str) -> int:
            v = int(float(s[key]))
            return v if 1 <= v <= 0xFE else 0

        a.hotkeys = (vk("hk1"), vk("hk2"), vk("hk3"))
        profiles = []
        for prefix in ("hk1", "hk2", "hk3"):
            profiles.append((
                float(s[f"{prefix}_sens"]),
                float(s[f"{prefix}_gain"]),
                float(s[f"{prefix}_aimh"]) / 100.0,
                float(s[f"{prefix}_fov"]),
            ))
        a._profiles = tuple(profiles)
        a._active_profile = 0
        a.sens, a.gain, a.aim_h, a.fov = a._profiles[0]
        for i, (sens, gain, aim_h, fov) in enumerate(a._profiles):
            print(f"[config] hk{i + 1}: key={a.hotkeys[i]} fov={fov:g} "
                  f"sens={sens:g} gain={gain:g} aimh={aim_h * 100:g}")

    def has_binding(self) -> bool:
        return any(self.hotkeys)

    def hotkey_down(self) -> bool:
        if not self.ok:
            return False
        return any(self._input.is_key_down(vk) for vk in self.hotkeys)

    def _quant(self, x: float) -> int:
        return math.floor(x + 0.5)

    def _assoc_thresholds(self, box_w: float, box_h: float,
                          obs_dt: float) -> tuple[float, float]:
        # Target-box dimensions (not the image dimensions) provide a scale;
        # uncertainty grows with elapsed time and cold-start velocity estimates.
        box_ref = max(12.0, min(160.0, max(box_w, 0.55 * box_h)))
        vx, vy = self._hk2_motion.velocity
        speed = math.hypot(vx, vy)
        n_samples = self._hk2_motion.sample_count
        warmup = (8.0 * max(0, 4 - n_samples) / 4.0
                  if self._obs_ctr is not None else 0.0)
        motion_uncertainty = min(
            28.0, (0.5 * speed + 300.0) * min(0.080, max(0.0, obs_dt)))
        assoc_r = min(55.0, max(18.0,
                                0.30 * box_ref + motion_uncertainty + warmup))
        switch_r = min(75.0, max(24.0,
                                 0.45 * box_ref + 1.25 * motion_uncertainty + warmup))
        return assoc_r, max(assoc_r, switch_r)

    def _pick(self, boxes, cx: float, cy: float, pred_ctr=None, obs_dt: float = 0.0):
        reticle_best = None
        reticle_score = None
        strong_lock = None
        soft_lock = None
        self.n_fov = 0
        self._ctr = None
        self._box_size = (0.0, 0.0)
        self._assoc_match = False
        self._assoc_strength = None
        self._assoc_distance = None
        fov_pct = min(100.0, max(1.0, float(self.fov)))
        fov_px = math.hypot(cx, cy) * fov_pct / 100.0

        for b in boxes:
            x1, y1, x2, y2 = map(float, b)
            nx = min(max(cx, x1), x2)
            ny = min(max(cy, y1), y2)
            if math.hypot(cx - nx, cy - ny) > fov_px:
                continue
            self.n_fov += 1
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            bx, by = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            aim_y = y1 + (y2 - y1) * self.aim_h
            score = math.hypot(cx - bx, cy - aim_y)
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                score -= 20.0
            candidate = (score, (bx, aim_y), (bx, by), (bw, bh))
            if reticle_score is None or score < reticle_score:
                reticle_score, reticle_best = score, candidate

            if pred_ctr is not None:
                dist = math.hypot(bx - pred_ctr[0], by - pred_ctr[1])
                assoc_r, switch_r = self._assoc_thresholds(bw, bh, obs_dt)
                if dist <= assoc_r:
                    item = (dist, score, candidate)
                    if strong_lock is None or item[:2] < strong_lock[:2]:
                        strong_lock = item
                elif dist <= switch_r:
                    item = (dist, score, candidate)
                    if soft_lock is None or item[:2] < soft_lock[:2]:
                        soft_lock = item

        # Prefer a candidate associated with the predicted box center over a
        # newly acquired target chosen only by reticle distance. The wider
        # switch gate is a hysteresis band; the narrower gate is a strong match.
        chosen = strong_lock[2] if strong_lock is not None else None
        if chosen is not None:
            self._assoc_match = True
            self._assoc_strength = "strong"
            self._assoc_distance = strong_lock[0]
        elif soft_lock is not None:
            chosen = soft_lock[2]
            self._assoc_match = True
            self._assoc_strength = "soft"
            self._assoc_distance = soft_lock[0]
        else:
            chosen = reticle_best

        if chosen is None:
            return None
        _, aim_point, box_center, box_size = chosen
        self._ctr = box_center
        self._box_size = box_size
        return aim_point

    def _retire_sent(self, frame_ts: float) -> None:
        # A command is removed from the observation-space flight queue only when
        # its estimated effect time precedes this frame's user-mode timestamp.
        pending = []
        for sent_ts, px_x, px_y in self._sent:
            if frame_ts - sent_ts >= self.t_act:
                self._fly_x -= px_x
                self._fly_y -= px_y
                self._landed_since_obs[0] += px_x
                self._landed_since_obs[1] += px_y
            else:
                pending.append([sent_ts, px_x, px_y])
        self._sent = pending

    def _predict_lock_center(self, frame_ts: float):
        if self._obs_ctr is None or self._obs_frame_ts is None:
            return None, 0.0
        raw_dt = frame_ts - self._obs_frame_ts
        # A lock older than T_KILL is not extrapolated; reacquire rather than
        # letting an old velocity pull association toward a stale location.
        if raw_dt < 0.0 or raw_dt > self.T_KILL:
            return None, max(0.0, raw_dt)
        obs_dt = min(self.T_KILL, max(0.0, raw_dt))
        vx, vy = self._hk2_motion.velocity
        pred_x = self._obs_ctr[0] + vx * obs_dt - self._landed_since_obs[0]
        pred_y = self._obs_ctr[1] + vy * obs_dt - self._landed_since_obs[1]
        return (pred_x, pred_y), obs_dt

    def reset_motion(self, now: Optional[float] = None) -> None:
        self._hk2_motion.reset()
        if now is None:
            self._t_seen = 0.0
            self._t_last = None
        else:
            self._cool_until = now + self.pause_s
            self._t_seen = now
        self._lock = self._lock_ctr = self._ctr = None
        self._box_size = (0.0, 0.0)
        self._obs_ctr = None
        self._obs_frame_ts = None
        self._obs_box_size = (0.0, 0.0)
        self._landed_since_obs = [0.0, 0.0]
        self._assoc_match = False
        self._assoc_strength = None
        self._assoc_distance = None
        self._debug_raw = None
        self._res = (0.0, 0.0)
        self._idle_cmds = 0
        self._sent = []
        self._fly_x = self._fly_y = 0.0

    # Keep backwards-compatible alias.
    _reset_motion = reset_motion

    def _soft_switch(self) -> None:
        self._hk2_motion.reset()
        self._res = (0.0, 0.0)
        self._idle_cmds = 0
        self._assoc_match = False

    def _lost(self, now: float, dt: float = 0.016) -> None:
        if self._lock is not None and now - self._t_seen >= max(3.0 * dt, self.T_KILL):
            self.reset_motion(now)

    def tick(self, now: float) -> None:
        self._lost(now, self._dt)

    def step(self, boxes, scores, w: int, h: int, conf_min: float = 0.0,
             frame_ts: Optional[float] = None) -> None:
        self._debug_raw = None
        self.n_obj = 0 if boxes is None else len(boxes)
        self.n_tgt = self.n_fov = 0
        self.armed = False
        if not self.ok or not self.enabled:
            return

        step_ts = time.perf_counter()
        # frame_ts is a provider presentation timestamp when available; otherwise
        # it is the best user-mode read timestamp exposed by the capture backend.
        if (frame_ts is None or not math.isfinite(float(frame_ts))
                or frame_ts <= 0.0 or frame_ts > step_ts):
            frame_ts = step_ts
        else:
            frame_ts = float(frame_ts)

        def _vk_priority(vk: int) -> int:
            if vk == 6:       # M5 (X2): highest priority
                return 4
            if vk == 2:       # RMB: second highest (below M5, above everything else)
                return 3
            if vk == 1:       # LMB: lowest priority
                return 1
            return 2          # other bound keys (M4, MMB, keyboard, etc.)

        active_profile = None
        best_rank = None
        for i, vk in enumerate(self.hotkeys):
            if vk and self._input.is_key_down(vk):
                rank = (_vk_priority(vk), i)
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    active_profile = i
        if active_profile is None:
            self.reset_motion()
            return
        if active_profile != self._active_profile:
            # Profile changes can alter aim_h/sensitivity, but not target identity.
            # Track velocity is based on the box center, so reset only output
            # smoothing and residuals rather than the target motion fit.
            self._hk2_motion.reset_output()
            self._res = (0.0, 0.0)
            self._idle_cmds = 0
        self._active_profile = active_profile
        self.sens, self.gain, self.aim_h, self.fov = self._profiles[active_profile]
        self.armed = True
        # Safety gate: never inject outside the target window.
        if not self.observe_only and self.fg is not None and not self.fg.allow():
            self.armed = False
            self.reset_motion()
            return
        if step_ts < self._cool_until:
            return

        if self._t_last is None:
            dt = max(1e-3, float(getattr(self, "nominal_dt", 1.0 / 120.0)))
        else:
            dt = min(0.033, max(0.0001, step_ts - self._t_last))
        self._t_last = step_ts
        self._dt = dt

        # Reject frames that waited too long after the reader handed them off.
        # This is a ready-age guard, not a hardware capture-age guarantee.
        ready_age = max(0.0, step_ts - frame_ts)
        if ready_age > self.T_KILL:
            self._lost(step_ts, dt)
            return

        if self.t_act_ms > 0.0:
            self.t_act = self.t_act_ms / 1000.0
            self.t_obs = ready_age
        else:
            # Legacy mode already folds observation delay into t_land.
            self.t_act = self.t_land
            self.t_obs = 0.0

        # Retire against the image timestamp, not the later inference/control time.
        self._retire_sent(frame_ts)

        cx, cy = w * 0.5, h * 0.5
        if boxes is None or len(boxes) == 0:
            self._lost(step_ts, dt)
            return
        if conf_min > 0.0 and scores is not None and len(scores) == len(boxes):
            thr = conf_min if self._lock is None else max(0.05, conf_min - 0.1)
            boxes = boxes[scores >= thr]
            if len(boxes) == 0:
                self._lost(step_ts, dt)
                return
        self.n_tgt = len(boxes)

        pred_ctr, obs_dt = self._predict_lock_center(frame_ts)
        c = self._pick(boxes, cx, cy, pred_ctr=pred_ctr, obs_dt=obs_dt)
        if c is None:
            self._lost(step_ts, dt)
            return
        self._t_seen = step_ts
        same_lock = self._lock is not None and self._assoc_match
        if not same_lock:
            self._soft_switch()

        landed_px = (self._landed_since_obs[0], self._landed_since_obs[1])
        self._landed_since_obs = [0.0, 0.0]
        self._obs_ctr = self._ctr
        self._obs_frame_ts = frame_ts
        self._obs_box_size = self._box_size
        self._debug_raw = (float(c[0]), float(c[1]))
        self._lock = c
        self._lock_ctr = self._ctr
        self._err_sum += math.hypot(c[0] - cx, c[1] - cy)
        self._t_obs_sum += self.t_obs
        self._t_act_sum += self.t_act
        self._err_n += 1

        # Track velocity at the box center; control still uses the configured aim point.
        gx, gy = self._hk2_motion.move(
            c, self._ctr, (cx, cy), landed_px,
            (self._fly_x, self._fly_y),
            step_ts, frame_ts, dt, self.t_obs + self.t_act,
            self.sens, self.gain, self.tau, self.max_speed,
            adaptive=(self.hotkeys[active_profile] != 1))
        self._cmd_sum += math.hypot(gx, gy)
        self._cmd_n += 1
        if self.observe_only:
            # Dry-run still updates association and motion estimates, but never injects.
            return
        if not (gx or gy):
            self._idle_cmds += 1
            if self._idle_cmds >= 8:
                self._res = (0.0, 0.0)
            return
        self._idle_cmds = 0
        rx, ry = self._res[0] + gx, self._res[1] + gy
        ix, iy = self._quant(rx), self._quant(ry)
        self._res = (rx - ix, ry - iy)
        if ix or iy:
            sent = self._input.send_relative_move(ix, iy)
            if sent == 1:
                self._si_bad = 0
                # Store screen pixels at the sensitivity active when sent.
                px_x, px_y = ix * self.sens, iy * self.sens
                send_ts = time.perf_counter()
                self._sent.append([send_ts, px_x, px_y])
                self._fly_x += px_x
                self._fly_y += px_y
                # Do not move _lock/_lock_ctr at send time; the change is not
                # assumed visible until a later observation frame includes it.
            else:
                self._res = (rx, ry)
                self._si_bad += 1
                if self._si_bad == 5:
                    print(f"[aim] SendInput failing ({sent}) - aim disabled")
                    self.ok = False

    def stats_take(self) -> dict:
        n = self._err_n
        out = dict(
            t_act=(self._t_act_sum / n) * 1e3 if n else self.t_act * 1e3,
            t_obs=(self._t_obs_sum / n) * 1e3 if n else self.t_obs * 1e3,
            e=self._err_sum / n if n else 0.0,
            cmd=self._cmd_sum / self._cmd_n if self._cmd_n else 0.0,
            n=n,
        )
        self._err_sum = self._cmd_sum = self._t_obs_sum = self._t_act_sum = 0.0
        self._err_n = self._cmd_n = 0
        return out


def create_aim(args, aim_settings: dict, input_backend=None):
    if args.no_aim:
        return None, 0.0
    aim = AimAssist(input_backend=input_backend)
    if not aim.ok:
        return None, 0.0
    AimAssist.apply_settings(aim, aim_settings)
    aim.observe_only = bool(args.observe_only)
    if aim.observe_only:
        print("[observe] NO mouse injection. Hold an aim hotkey to display the selected raw point.")
    return aim, float(aim_settings.get("conf", 0.0))

# ==============================================================================
# PREVIEW WINDOW (from preview.py)
# ==============================================================================

def ui_key() -> int:
    try:
        return cv2.pollKey() if hasattr(cv2, "pollKey") else (cv2.waitKey(1) & 0xFF)
    except Exception:
        return -1


def draw(frame, boxes, scores, classes, names: list[str]) -> None:
    h, w = frame.shape[:2]
    for box, score, cls in zip(boxes, scores, classes):
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        label = f"{names[int(cls)] if 0 <= int(cls) < len(names) else int(cls)} {score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(frame, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1, cv2.LINE_AA)


class PreviewWindow:
    """Manages optional OpenCV preview window, topmost retries, and HUD drawing."""

    def __init__(self, enabled: bool, no_topmost: bool = False, title: str = "detect"):
        self.enabled = enabled
        self.title = title
        self._no_topmost = no_topmost
        self._topmost_done = False
        self._topmost_warned = False
        self._topmost_attempts = [0.3, 0.6, 1.0, 1.5, 2.5]
        self._t_run0 = time.perf_counter()
        self._preview_due = 0.0
        self._preview_dt = 0.0
        self._closed = False
        if self.enabled:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            set_dark_titlebar(self.title)

    def configure_rate(self, capture_hz: int, preview_fps_arg: int) -> None:
        preview_fps = capture_hz if preview_fps_arg <= 0 else preview_fps_arg
        self._preview_dt = 1.0 / preview_fps
        if self.enabled:
            mode = "follows capture target" if preview_fps_arg <= 0 else "manual cap"
            print(f"[preview] cap {preview_fps} FPS ({mode}); "
                  "actual refresh is limited by synchronous inference")

    def maybe_set_topmost(self, now: float) -> None:
        if not self.enabled or self._no_topmost or self._topmost_done or self._topmost_warned:
            return
        el = now - self._t_run0
        if self._topmost_attempts and el >= self._topmost_attempts[0]:
            self._topmost_attempts.pop(0)
            ok, msg = set_topmost(self.title)
            if ok:
                self._topmost_done = True
                print(f"topmost: on ({msg})")
            elif not self._topmost_attempts:
                self._topmost_warned = True
                print(f"topmost: failed - {msg}")

    def maybe_render(self, vis, boxes, scores, classes, names: list[str],
                     det_ep_tag: str, fps: float, ms_cap: float, ms_inf: float,
                     ms_draw: float, ms_loop: float, aim=None) -> float | None:
        """Render frame if due; returns draw duration in ms or None if skipped."""
        if not self.enabled:
            return None
        now = time.perf_counter()
        if now < self._preview_due:
            return None

        draw(vis, boxes, scores, classes, names)
        if aim is not None:
            point = aim.debug_raw
            if aim.armed and point is not None:
                marker = (round(point[0]), round(point[1]))
                cv2.circle(vis, marker, 3, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(vis, marker, 2, (255, 255, 0), -1, cv2.LINE_AA)
            if aim.observe_only:
                legend, color = "OBSERVE ONLY - NO MOUSE OUTPUT", (255, 255, 0)
            else:
                legend, color = "TRACK | RAW point", (200, 200, 200)
            legend_pos = (8, vis.shape[0] - 10)
            cv2.putText(vis, legend, legend_pos, cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, legend, legend_pos, cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, color, 1, cv2.LINE_AA)
        cv2.putText(vis, f"{det_ep_tag} sync  {fps:.0f} FPS  {len(boxes)} obj",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, f"cap {ms_cap:.1f}  inf {ms_inf:.1f}  "
                         f"draw {ms_draw:.1f}  loop {ms_loop:.1f} ms",
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imshow(self.title, vis)
        done = time.perf_counter()
        self._preview_due = now + self._preview_dt
        return (done - now) * 1e3

    def poll_key(self) -> int:
        return ui_key() if self.enabled else -1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.enabled:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

# ==============================================================================
# CONFIG UI PANEL (from config_ui.py)
# ==============================================================================

VK_INSERT = 0x2D

# Common Windows Virtual-Key presets for user-friendly selection.
VK_PRESETS: list[tuple[int, str]] = [
    (0, "None"),
    (1, "LMB"),
    (2, "RMB"),
    (4, "MMB"),
    (5, "M4"),
    (6, "M5"),
    (8, "Bksp"),
    (9, "Tab"),
    (13, "Enter"),
    (16, "Shift"),
    (17, "Ctrl"),
    (18, "Alt"),
    (20, "Caps"),
    (32, "Space"),
    (37, "Left"),
    (38, "Up"),
    (39, "Right"),
    (40, "Down"),
    (187, "="),
    (188, ","),
    (189, "-"),
    (190, "."),
    (191, "/"),
    (192, "`"),
    (219, "["),
    (220, "\\"),
    (221, "]"),
    (222, "'"),
]
VK_LABEL_MAP = {vk: label for vk, label in VK_PRESETS}


def format_vk(vk: int) -> str:
    iv = int(vk)
    if iv in VK_LABEL_MAP:
        return VK_LABEL_MAP[iv]
    if 48 <= iv <= 57 or 65 <= iv <= 90:
        return chr(iv)
    if 96 <= iv <= 105:
        return f"Num{iv - 96}"
    if 112 <= iv <= 123:
        return f"F{iv - 111}"
    return f"VK {iv}"


def parse_vk(text: str) -> int:
    head = text.strip().split("-", 1)[0].strip()
    return int(float(head))



def _is_vk_down(vk: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0 or sys.platform != "win32":
        return True
    try:
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return True


def _apply_win_dark_titlebar(root: tk.Tk) -> None:
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        dwm = ctypes.windll.dwmapi
        dwm.DwmSetWindowAttribute.argtypes = [
            wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
        ]
        dwm.DwmSetWindowAttribute.restype = ctypes.c_long
        for attr in (20, 19):
            val = wintypes.BOOL(True)
            if dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)) == 0:
                break
    except Exception:
        pass


class _HudSlider:
    """Ultra-clean minimalist hairline slider with crisp monospace readout."""

    def __init__(
        self,
        parent,
        label: str,
        lo: float,
        hi: float,
        step: float,
        suffix: str = "",
        is_int: bool = False,
        accent_value: bool = False,
        on_change=None,
        on_release=None,
    ):
        self.lo = float(lo)
        self.hi = float(hi)
        self.step = float(step)
        self.suffix = suffix
        self.is_int = is_int
        self.accent_value = accent_value
        self.on_change = on_change
        self.on_release = on_release
        self.value = float(lo)
        self._dragging = False
        self._hovered = False
        self._wheel_hide_job = None

        bg = ConfigPanel.BG
        self.frame = tk.Frame(parent, bg=bg)

        top = tk.Frame(self.frame, bg=bg)
        top.pack(fill="x", pady=(0, 6))
        self.top = top

        self._label_lbl = tk.Label(
            top, text=label, bg=bg, fg=ConfigPanel.LABEL_FG,
            font=(ConfigPanel.FONT, 9), anchor="w",
        )
        self._label_lbl.pack(side="left")

        val_fg = ConfigPanel.FG if accent_value else ConfigPanel.VAL_FG
        self._val_lbl = tk.Label(
            top, text="", bg=bg, fg=val_fg,
            font=(ConfigPanel.MONO, 10), anchor="e", width=7,
        )
        self._val_lbl.pack(side="right")

        self.canvas = tk.Canvas(
            self.frame, width=312, height=22, bg=bg, highlightthickness=0, bd=0, cursor="hand2"
        )
        self.canvas.pack(fill="x")
        self.canvas.bind("<Configure>", lambda _e: self._redraw())
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Enter>", self._on_enter)
        self.canvas.bind("<Leave>", self._on_leave)

    def _fmt(self, val: float) -> str:
        if self.is_int:
            num = str(int(round(val)))
        elif self.step >= 0.1:
            num = f"{val:.1f}"
        else:
            num = f"{val:.2f}"
        return f"{num}{self.suffix}"

    def set(self, val: float, notify: bool = False) -> None:
        clamped = min(self.hi, max(self.lo, float(val)))
        if self.step > 0:
            clamped = round(clamped / self.step) * self.step
            clamped = min(self.hi, max(self.lo, clamped))
        self.value = round(clamped, 4)
        self._val_lbl.configure(text=self._fmt(self.value))
        self._redraw()
        if notify and self.on_change is not None:
            self.on_change(self.value)

    def _x_to_val(self, x: float) -> float:
        w = self.canvas.winfo_width()
        if w <= 2:
            w = int(self.canvas.cget("width"))
        pad = 7.0
        span = max(1.0, w - 2.0 * pad)
        frac = min(1.0, max(0.0, (x - pad) / span))
        return self.lo + frac * (self.hi - self.lo)

    def _on_enter(self, _event) -> None:
        self._hovered = True
        self._redraw()

    def _on_leave(self, _event) -> None:
        self._hovered = False
        if not self._dragging:
            self._redraw()

    def _on_press(self, event) -> None:
        self._dragging = True
        self._val_lbl.configure(fg=ConfigPanel.FG)
        self.set(self._x_to_val(event.x), notify=True)

    def _on_drag(self, event) -> None:
        self.set(self._x_to_val(event.x), notify=True)

    def _on_release(self, _event) -> None:
        self._dragging = False
        if not self.accent_value:
            self._val_lbl.configure(fg=ConfigPanel.VAL_FG)
        self._redraw()
        if self.on_release is not None:
            self.on_release()

    def _on_wheel(self, event) -> None:
        delta = 1 if event.delta > 0 else -1
        step = self.step if self.step > 0 else (self.hi - self.lo) / 50.0
        self.set(self.value + delta * step, notify=True)
        if self.on_release is not None:
            if self._wheel_hide_job is not None:
                try:
                    self.canvas.after_cancel(self._wheel_hide_job)
                except Exception:
                    pass
            self._wheel_hide_job = self.canvas.after(550, self._finish_wheel)

    def _finish_wheel(self) -> None:
        self._wheel_hide_job = None
        if not self._dragging and self.on_release is not None:
            self.on_release()

    def _redraw(self) -> None:
        c = self.canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w <= 2:
            w = int(c.cget("width"))
        if h <= 2:
            h = int(c.cget("height"))
        pad = 7.0
        cy = h / 2.0
        span = max(1.0, w - 2.0 * pad)
        frac = (self.value - self.lo) / max(1e-9, self.hi - self.lo)
        frac = min(1.0, max(0.0, frac))
        tx = pad + frac * span

        # Sleek 2px hairline track
        c.create_line(
            pad, cy, w - pad, cy,
            fill=ConfigPanel.TRACK_BG, width=2, capstyle=tk.ROUND,
        )
        # Clean active fill
        fill_color = ConfigPanel.ACCENT if (self._dragging or self._hovered) else ConfigPanel.TRACK_FILL
        if tx > pad:
            c.create_line(
                pad, cy, tx, cy,
                fill=fill_color, width=2, capstyle=tk.ROUND,
            )
        # Minimalist crisp solid dot thumb (no clunky double-ring)
        r = 5.5 if self._dragging else (5.0 if self._hovered else 4.2)
        thumb_fill = "#ffffff" if (self._dragging or self._hovered) else "#d8dce8"
        c.create_oval(
            tx - r, cy - r, tx + r, cy + r,
            fill=thumb_fill, outline="",
        )

class _FovOverlay:
    """Click-through transparent topmost circle overlay matching AimAssist FOV radius."""

    KEY_COLOR = "#ff00ff"
    KEY_COLORREF = 0x00FF00FF  # Win32 COLORREF (0x00BBGGRR) for #ff00ff

    def __init__(self, master):
        self._master = master
        self._win = None
        self._canvas = None
        self._oval_id = None
        self._box_size = 0
        self._visible = False
        self._color = "#ffffff"
        self._alpha = 150  # 0..255 (~59% opacity)

    def _dpi_scale(self) -> float:
        """Return physical_px / tk_px ratio (e.g. 1.5 on 4K@150% if Tk is virtualized, 1.0 if DPI-aware)."""
        if sys.platform != "win32":
            return 1.0
        try:
            tk_w = float(self._master.winfo_screenwidth())
            if tk_w <= 0:
                return 1.0
            u32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            hdc = u32.GetDC(0)
            if not hdc:
                return 1.0
            try:
                # DESKTOPHORZRES (118) always returns true physical monitor width.
                phys_w = float(gdi32.GetDeviceCaps(hdc, 118))
            finally:
                u32.ReleaseDC(0, hdc)
            if phys_w > 0:
                scale = phys_w / tk_w
                if 0.5 <= scale <= 4.0:
                    return scale
        except Exception:
            pass
        return 1.0

    def _ensure_window(self, crop: int, scale: float) -> None:
        max_size = max(64, int(math.ceil(math.hypot(float(crop), float(crop)) / scale)) + 16)
        if self._win is not None and self._box_size == max_size:
            return
        if self._win is not None:
            self.close()

        win = tk.Toplevel(self._master)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=self.KEY_COLOR)
        if sys.platform == "win32":
            win.attributes("-transparentcolor", self.KEY_COLOR)

        sw = self._master.winfo_screenwidth()
        sh = self._master.winfo_screenheight()
        x = (sw - max_size) // 2
        y = (sh - max_size) // 2
        win.geometry(f"{max_size}x{max_size}+{x}+{y}")

        canvas = tk.Canvas(
            win, width=max_size, height=max_size,
            bg=self.KEY_COLOR, highlightthickness=0, bd=0,
        )
        canvas.pack(fill="both", expand=True)
        oval_id = canvas.create_oval(
            0, 0, 0, 0, outline=self._color, width=2, fill="",
        )
        win.withdraw()
        self._win = win
        self._canvas = canvas
        self._oval_id = oval_id
        self._box_size = max_size

    def _apply_win32_layered(self, win) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes
            win.update_idletasks()
            u32 = ctypes.windll.user32
            hwnd = wintypes.HWND(win.winfo_id())
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000
            LWA_COLORKEY = 0x00000001
            LWA_ALPHA = 0x00000002
            SWP_NOSIZE = 0x0001
            SWP_NOMOVE = 0x0002
            SWP_NOZORDER = 0x0004
            SWP_NOACTIVATE = 0x0010
            SWP_FRAMECHANGED = 0x0020

            u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            u32.GetWindowLongW.restype = ctypes.c_long
            u32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
            u32.SetWindowLongW.restype = ctypes.c_long
            u32.SetLayeredWindowAttributes.argtypes = [
                wintypes.HWND, wintypes.DWORD, ctypes.c_ubyte, wintypes.DWORD,
            ]
            u32.SetLayeredWindowAttributes.restype = wintypes.BOOL
            u32.SetWindowPos.argtypes = [
                wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint,
            ]
            u32.SetWindowPos.restype = wintypes.BOOL

            style = u32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            new_style = style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            u32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
            # Set BOTH color-key transparency and per-window alpha atomically so
            # Windows never drops LWA_COLORKEY and paints an opaque black box.
            u32.SetLayeredWindowAttributes(
                hwnd, self.KEY_COLORREF, self._alpha, LWA_COLORKEY | LWA_ALPHA,
            )
            u32.SetWindowPos(
                hwnd, None, 0, 0, 0, 0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
        except Exception:
            pass

    def update(self, enabled: bool, fov_pct: float, crop: int = CROP, keep_master_above: bool = False) -> None:
        if not enabled:
            if self._win is not None and self._visible:
                self._win.withdraw()
                self._visible = False
            return
        scale = self._dpi_scale()
        self._ensure_window(int(crop), scale)
        pct = min(100.0, max(1.0, float(fov_pct)))
        half = max(1.0, float(crop) * 0.5)
        # Convert physical capture pixels into Tk logical pixels so the drawn
        # circle matches the exact physical FOV radius on 125%/150%/200% displays.
        r = (math.hypot(half, half) * pct / 100.0) / scale
        c = self._box_size * 0.5
        self._canvas.coords(self._oval_id, c - r, c - r, c + r, c + r)
        if not self._visible:
            self._win.deiconify()
            self._win.attributes("-topmost", True)
            self._apply_win32_layered(self._win)
            self._visible = True
        if keep_master_above:
            try:
                self._master.lift()
            except Exception:
                pass

    def close(self) -> None:
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None
            self._canvas = None
            self._oval_id = None
            self._box_size = 0
            self._visible = False

class ConfigPanel:
    """Minimalist Linear/Raycast-inspired dark HUD panel for editing config.json."""

    BG = "#0d0e12"
    BORDER = "#1e202b"
    DIVIDER = "#181a24"
    SURFACE = "#151720"
    SURFACE_HOVER = "#1d202d"
    FG = "#f2f4f8"
    LABEL_FG = "#9aa0b4"
    VAL_FG = "#cfd4e2"
    MUTED = "#656a7e"
    ACCENT = "#7c83ff"
    TRACK_BG = "#222533"
    TRACK_FILL = "#676ee8"
    FONT = "Microsoft YaHei UI" if sys.platform == "win32" else "Segoe UI"
    MONO = "Consolas" if sys.platform == "win32" else "monospace"

    def __init__(self, config_path: Path, embedded: bool = False, parent_pid: int = 0, crop: int = CROP):
        global tk, ttk
        if "tk" not in globals():
            import tkinter as tk
            from tkinter import ttk

        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass

        self.config_path = config_path
        self.embedded = embedded
        self.parent_pid = parent_pid
        self.crop = int(crop)
        self.root = tk.Tk()
        self.root.title("")
        self.root.configure(bg=self.BORDER)
        self.root.resizable(False, False)
        self.root.overrideredirect(True)

        self._state: dict = dict(AIM_DEFAULTS)
        self._profile = "hk1"
        self._visible = not embedded
        self._ins_down = False
        self._poll_tick = 0
        self._drag_x = 0
        self._drag_y = 0
        self._minimized = False
        self._prev_fg_hwnd = None
        self._listening_key = False
        self._listen_wait_lmb_up = False
        self._listen_job = None

        self._fov_overlay = _FovOverlay(self.root)
        self._build_ui()
        self._load_into_ui(initial=True)
        self._center_window()
        self._apply_win11_round_corners()

        if self.embedded:
            self.root.attributes("-topmost", True)
            self.root.protocol("WM_DELETE_WINDOW", self.hide)
            self.root.withdraw()
            self.root.after(40, self._poll_embedded)
        else:
            self.root.bind("<Map>", self._on_restore)

    def _center_window(self) -> None:
        self.root.update_idletasks()
        w = self.root.winfo_reqwidth()
        h = self.root.winfo_reqheight()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = max(20, (sw - w) // 2)
        y = max(20, (sh - h) // 2)
        self.root.geometry(f"+{x}+{y}")

    def _start_drag(self, event) -> None:
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _on_drag(self, event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def _minimize(self) -> None:
        if self.embedded:
            self.hide()
            return
        self._minimized = True
        self.root.overrideredirect(False)
        self.root.iconify()

    def _on_restore(self, _event=None) -> None:
        if self._minimized and self.root.state() == "normal":
            self._minimized = False
            self.root.overrideredirect(True)

    def _close_action(self) -> None:
        if self.embedded:
            self.hide()
        else:
            self._fov_overlay.close()
            self.root.destroy()

    def _panel_hwnd_win32(self):
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        u32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
        u32.GetAncestor.restype = wintypes.HWND
        raw = wintypes.HWND(self.root.winfo_id())
        return u32.GetAncestor(raw, 2) or raw  # GA_ROOT = 2

    def _force_foreground_win32(self, target_hwnd) -> bool:
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        u32.GetForegroundWindow.argtypes = []
        u32.GetForegroundWindow.restype = wintypes.HWND
        u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u32.GetWindowThreadProcessId.restype = wintypes.DWORD
        k32.GetCurrentThreadId.argtypes = []
        k32.GetCurrentThreadId.restype = wintypes.DWORD
        u32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        u32.AttachThreadInput.restype = wintypes.BOOL
        u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u32.ShowWindow.restype = wintypes.BOOL
        u32.BringWindowToTop.argtypes = [wintypes.HWND]
        u32.BringWindowToTop.restype = wintypes.BOOL
        u32.SetForegroundWindow.argtypes = [wintypes.HWND]
        u32.SetForegroundWindow.restype = wintypes.BOOL
        u32.SetActiveWindow.argtypes = [wintypes.HWND]
        u32.SetActiveWindow.restype = wintypes.HWND
        u32.keybd_event.argtypes = [ctypes.c_ubyte, ctypes.c_ubyte, wintypes.DWORD, ctypes.c_size_t]
        u32.keybd_event.restype = None

        fg_hwnd = u32.GetForegroundWindow()
        fg_tid = u32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        cur_tid = k32.GetCurrentThreadId()
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(u32.AttachThreadInput(fg_tid, cur_tid, True))
        try:
            u32.ShowWindow(target_hwnd, 5)  # SW_SHOW
            u32.BringWindowToTop(target_hwnd)
            u32.SetForegroundWindow(target_hwnd)
            u32.SetActiveWindow(target_hwnd)
        finally:
            if attached:
                u32.AttachThreadInput(fg_tid, cur_tid, False)

        if u32.GetForegroundWindow() == target_hwnd:
            return True

        # Fallback when Windows ForegroundLockTimeout blocks SetForegroundWindow:
        # a brief Alt key tap grants the calling process foreground activation.
        VK_MENU = 0x12
        KEYEVENTF_KEYUP = 0x0002
        u32.keybd_event(VK_MENU, 0, 0, 0)
        u32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
        u32.BringWindowToTop(target_hwnd)
        u32.SetForegroundWindow(target_hwnd)
        u32.SetActiveWindow(target_hwnd)
        return u32.GetForegroundWindow() == target_hwnd

    def _activate_win32_focus(self, move_cursor: bool = True) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes
            u32 = ctypes.windll.user32
            u32.GetForegroundWindow.argtypes = []
            u32.GetForegroundWindow.restype = wintypes.HWND
            u32.ClipCursor.argtypes = [ctypes.c_void_p]
            u32.ClipCursor.restype = wintypes.BOOL
            u32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
            u32.SetCursorPos.restype = wintypes.BOOL

            self.root.update_idletasks()
            panel_hwnd = self._panel_hwnd_win32()
            fg_hwnd = u32.GetForegroundWindow()
            if fg_hwnd and fg_hwnd != panel_hwnd:
                self._prev_fg_hwnd = fg_hwnd

            self._force_foreground_win32(panel_hwnd)
            # Release any cursor clip AFTER the previous app loses foreground so it won't re-clip.
            u32.ClipCursor(None)
            if move_cursor:
                cx = self.root.winfo_rootx() + max(20, self.root.winfo_width() // 2)
                cy = self.root.winfo_rooty() + max(20, self.root.winfo_height() // 2)
                u32.SetCursorPos(cx, cy)
        except Exception:
            pass

    def _ensure_panel_focus(self) -> None:
        if not self._visible or sys.platform != "win32":
            return
        try:
            from ctypes import wintypes
            u32 = ctypes.windll.user32
            u32.GetForegroundWindow.argtypes = []
            u32.GetForegroundWindow.restype = wintypes.HWND
            u32.ClipCursor.argtypes = [ctypes.c_void_p]
            u32.ClipCursor.restype = wintypes.BOOL
            panel_hwnd = self._panel_hwnd_win32()
            if u32.GetForegroundWindow() != panel_hwnd:
                self._force_foreground_win32(panel_hwnd)
            u32.ClipCursor(None)
        except Exception:
            pass

    def _restore_prev_focus(self) -> None:
        if sys.platform != "win32" or not self._prev_fg_hwnd:
            return
        try:
            from ctypes import wintypes
            u32 = ctypes.windll.user32
            u32.IsWindow.argtypes = [wintypes.HWND]
            u32.IsWindow.restype = wintypes.BOOL
            prev = self._prev_fg_hwnd
            self._prev_fg_hwnd = None
            if u32.IsWindow(prev):
                self._force_foreground_win32(prev)
        except Exception:
            pass

    def show(self) -> None:
        self._visible = True
        self._load_into_ui(initial=False)
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.root.lift()
        self.root.update_idletasks()
        self._apply_win11_round_corners()
        for slider in self._sliders.values():
            slider._redraw()
        cur_fov = float(self._state.get(f"{self._profile}_fov", 25.0))
        self._fov_overlay.update(True, cur_fov, crop=self.crop, keep_master_above=True)
        self._activate_win32_focus(move_cursor=True)
        try:
            self.root.focus_force()
        except Exception:
            pass
        self.root.after(60, self._ensure_panel_focus)

    def hide(self) -> None:
        self._stop_key_listen(restore_label=True)
        self._fov_overlay.update(False, 0.0, crop=self.crop)
        self.root.withdraw()
        self._visible = False
        self._restore_prev_focus()

    def toggle(self) -> None:
        if self._visible:
            self.hide()
        else:
            self.show()

    def _poll_embedded(self) -> None:
        down = _is_vk_down(VK_INSERT)
        if down and not self._ins_down:
            self.toggle()
        self._ins_down = down

        self._poll_tick += 1
        if self.parent_pid > 0 and (self._poll_tick % 25 == 0):
            if not _is_pid_alive(self.parent_pid):
                self._fov_overlay.close()
                self.root.destroy()
                return
        self.root.after(40, self._poll_embedded)

    def _apply_win11_round_corners(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes
            hwnd = self._panel_hwnd_win32()
            dwm = ctypes.windll.dwmapi
            dwm.DwmSetWindowAttribute.argtypes = [
                wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
            ]
            dwm.DwmSetWindowAttribute.restype = ctypes.c_long
            # DWMWA_WINDOW_CORNER_PREFERENCE = 33, DWMWCP_ROUND = 2
            pref = wintypes.DWORD(2)
            dwm.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref))
            # DWMWA_BORDER_COLOR = 34 (COLORREF 0x00BBGGRR for #242736)
            border_color = wintypes.DWORD(0x00362724)
            dwm.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border_color), ctypes.sizeof(border_color))
        except Exception:
            pass

    def _add_divider(self, parent, padx: int = 26) -> None:
        wrap = tk.Frame(parent, bg=self.BG, padx=padx)
        wrap.pack(fill="x")
        tk.Frame(wrap, bg=self.DIVIDER, height=1).pack(fill="x")

    def _build_ui(self) -> None:
        body = tk.Frame(self.root, bg=self.BG, width=364)
        body.pack(fill="both", expand=True, padx=1, pady=1)

        # Allow dragging the frameless card from any empty background space.
        body.bind("<ButtonPress-1>", self._start_drag)
        body.bind("<B1-Motion>", self._on_drag)

        # ---- Top Row: HK1 / HK2 / HK3 + Keybind Pill + Subtle Close ----
        tabs = tk.Frame(body, bg=self.BG, padx=26, pady=0)
        tabs.pack(fill="x", pady=(20, 16))
        tabs.bind("<ButtonPress-1>", self._start_drag)
        tabs.bind("<B1-Motion>", self._on_drag)

        self._tab_btns: dict[str, tk.Label] = {}
        self._tab_bars: dict[str, tk.Frame] = {}
        for idx, (pid, label) in enumerate((("hk1", "HK1"), ("hk2", "HK2"), ("hk3", "HK3"))):
            tab = tk.Frame(tabs, bg=self.BG, cursor="hand2")
            tab.pack(side="left", padx=(0, 18 if idx < 2 else 0))
            active = pid == "hk1"
            btn = tk.Label(
                tab, text=label, bg=self.BG,
                fg=self.FG if active else self.MUTED,
                font=(self.FONT, 10, "bold") if active else (self.FONT, 10),
                pady=3, cursor="hand2",
            )
            btn.pack()
            bar = tk.Frame(tab, bg=self.ACCENT if active else self.BG, height=2)
            bar.pack(fill="x", pady=(2, 0))
            self._tab_btns[pid] = btn
            self._tab_bars[pid] = bar
            for w in (tab, btn, bar):
                w.bind("<Button-1>", lambda _e, p=pid: self._switch_profile(p))

        close_btn = tk.Label(
            tabs, text="✕", bg=self.BG, fg="#45495c",
            font=(self.FONT, 9), padx=4, cursor="hand2",
        )
        close_btn.pack(side="right", pady=(1, 0))
        close_btn.bind("<Button-1>", lambda _e: self._close_action())
        close_btn.bind("<Enter>", lambda _e: close_btn.configure(fg=self.FG))
        close_btn.bind("<Leave>", lambda _e: close_btn.configure(fg="#45495c"))

        self._key_border = tk.Frame(tabs, bg=self.BORDER, padx=1, pady=1)
        self._key_border.pack(side="right", padx=(0, 10), pady=(1, 0))
        self._key_box = tk.Frame(self._key_border, bg=self.SURFACE, padx=11, pady=3, cursor="hand2")
        self._key_box.pack()

        self._key_lbl = tk.Label(
            self._key_box, text="LMB", bg=self.SURFACE, fg=self.FG,
            font=(self.FONT, 9), cursor="hand2",
        )
        self._key_lbl.pack()

        for w in (self._key_box, self._key_lbl):
            w.bind("<Button-1>", self._start_key_listen)
            w.bind("<Enter>", lambda _e: self._set_key_hover(True))
            w.bind("<Leave>", lambda _e: self._set_key_hover(False))

        self._add_divider(body)

        # ---- 5 Core Sliders (FOV / Sens / Gain / Smooth / Hitbox) ----
        self._sliders: dict[str, _HudSlider] = {}
        slider_specs = [
            ("fov", "FOV", 1.0, 100.0, 0.5, "%", False, False),
            ("sens", "Sens", 0.2, 20.0, 0.1, "", False, False),
            ("gain", "Gain", 0.05, 3.0, 0.05, "", False, True),
            ("tau", "Smooth", 1.0, 100.0, 1.0, "ms", True, False),
            ("aimh", "Hitbox", 0.0, 100.0, 1.0, "%", True, False),
        ]
        for idx, (key, label, lo, hi, step, suffix, is_int, accent_val) in enumerate(slider_specs):
            is_first = idx == 0
            is_last = idx == len(slider_specs) - 1
            row = tk.Frame(body, bg=self.BG, padx=26, pady=0)
            row.pack(fill="x", pady=(18 if is_first else 0, 26 if is_last else 16))
            row.bind("<ButtonPress-1>", self._start_drag)
            row.bind("<B1-Motion>", self._on_drag)
            slider = _HudSlider(
                row, label=label, lo=lo, hi=hi, step=step,
                suffix=suffix, is_int=is_int, accent_value=accent_val,
                on_change=lambda v, k=key: self._on_slider_change(k, v),
                on_release=lambda k=key: self._on_slider_release(k),
            )
            slider.frame.pack(fill="x")
            self._sliders[key] = slider

        self.root.bind("<Control-s>", lambda _e: self._save())
    def _set_key_hover(self, hovered: bool) -> None:
        if self._listening_key:
            return
        bg = self.SURFACE_HOVER if hovered else self.SURFACE
        self._key_box.configure(bg=bg)
        self._key_lbl.configure(bg=bg)

    def _start_key_listen(self, _event=None) -> None:
        if self._listening_key:
            return
        self._listening_key = True
        self._listen_wait_lmb_up = True
        self._key_border.configure(bg=self.ACCENT)
        listen_bg = "#171a2b"
        self._key_box.configure(bg=listen_bg)
        self._key_lbl.configure(text="Press key...", bg=listen_bg, fg=self.ACCENT)
        self._poll_key_listen()

    def _stop_key_listen(self, restore_label: bool = True) -> None:
        self._listening_key = False
        self._listen_wait_lmb_up = False
        if self._listen_job is not None:
            try:
                self.root.after_cancel(self._listen_job)
            except Exception:
                pass
            self._listen_job = None
        self._key_border.configure(bg=self.BORDER)
        self._key_box.configure(bg=self.SURFACE)
        self._key_lbl.configure(bg=self.SURFACE, fg=self.FG)
        if restore_label:
            vk = int(float(self._state.get(self._profile, 0)))
            self._key_lbl.configure(text=format_vk(vk))

    def _poll_key_listen(self) -> None:
        if not self._listening_key:
            return
        if self._listen_wait_lmb_up:
            if _is_vk_down(1):
                self._listen_job = self.root.after(15, self._poll_key_listen)
                return
            self._listen_wait_lmb_up = False
            self._listen_job = self.root.after(15, self._poll_key_listen)
            return

        for vk in range(1, 255):
            if vk == VK_INSERT:
                continue
            if 0xA0 <= vk <= 0xA5:
                continue
            if _is_vk_down(vk):
                bound = 0 if vk == 27 else vk
                self._select_vk(bound)
                return

        self._listen_job = self.root.after(15, self._poll_key_listen)

    def _select_vk(self, vk_code: int) -> None:
        self._state[self._profile] = int(vk_code)
        self._stop_key_listen(restore_label=True)
        self._save()

    def _on_slider_release(self, key: str) -> None:
        self._save()

    def _switch_profile(self, profile: str) -> None:
        if profile not in ("hk1", "hk2", "hk3"):
            return
        self._stop_key_listen(restore_label=False)
        self._profile = profile
        for pid in ("hk1", "hk2", "hk3"):
            active = pid == profile
            self._tab_btns[pid].configure(
                fg=self.FG if active else self.MUTED,
                font=(self.FONT, 10, "bold") if active else (self.FONT, 10),
            )
            self._tab_bars[pid].configure(bg=self.ACCENT if active else self.BG)
        self._sync_controls_from_state()
    def _on_slider_change(self, key: str, val: float) -> None:
        if key == "tau":
            self._state["tau"] = round(val, 4)
        else:
            self._state[f"{self._profile}_{key}"] = round(val, 4)
            if key == "fov":
                self._fov_overlay.update(True, val, crop=self.crop, keep_master_above=self._visible)

    def _sync_controls_from_state(self) -> None:
        p = self._profile
        vk = int(float(self._state.get(p, 0)))
        self._key_lbl.configure(text=format_vk(vk))
        self._sliders["fov"].set(float(self._state.get(f"{p}_fov", 25.0)))
        self._sliders["sens"].set(float(self._state.get(f"{p}_sens", 2.5)))
        self._sliders["gain"].set(float(self._state.get(f"{p}_gain", 2.9)))
        self._sliders["tau"].set(float(self._state.get("tau", 25.0)))
        self._sliders["aimh"].set(float(self._state.get(f"{p}_aimh", 15.0)))
        if self._visible:
            cur_fov = float(self._state.get(f"{p}_fov", 25.0))
            self._fov_overlay.update(True, cur_fov, crop=self.crop, keep_master_above=True)

    def _load_into_ui(self, initial: bool = False) -> None:
        try:
            self._state = load_aim_settings(self.config_path, create_if_missing=initial)
        except Exception:
            self._state = dict(AIM_DEFAULTS)
        self._sync_controls_from_state()

    def _save(self) -> None:
        try:
            self._state["enabled"] = 1
            self._state["fps"] = 120
            validate_aim_settings(self._state)
            save_aim_settings(self.config_path, self._state)
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()


def parse_ui_args(here: Path, argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(here / CONFIG_FILENAME))
    p.add_argument("--embedded", action="store_true",
                   help="start hidden and toggle show/hide with the Insert key")
    p.add_argument("--parent-pid", type=int, default=0,
                   help="exit automatically if parent process terminates")
    p.add_argument("--crop", type=int, default=CROP,
                   help="capture crop size in pixels for FOV circle scale")
    return p.parse_args(argv)


def ui_main(argv: Optional[list[str]] = None) -> None:
    here = Path(__file__).resolve().parent
    args = parse_ui_args(here, argv)
    ConfigPanel(
        Path(args.config),
        embedded=bool(args.embedded),
        parent_pid=int(args.parent_pid),
        crop=int(args.crop),
    ).run()

# ==============================================================================
# MAIN LOOP (from main.py)
# ==============================================================================

def _file_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _launch_embedded_menu(entry: Path, config_path: Path, crop: int = CROP) -> Optional[subprocess.Popen]:
    cmd = [
        sys.executable,
        str(entry),
        "--ui",
        "--embedded",
        "--config", str(config_path),
        "--parent-pid", str(os.getpid()),
        "--crop", str(int(crop)),
    ]
    kwargs: dict = {"cwd": str(entry.parent)}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.Popen(cmd, **kwargs)
        print("[menu] built-in panel ready (press Insert to show/hide)")
        return proc
    except Exception as e:
        print(f"[menu] failed to launch config panel: {e}")
        return None


def main() -> None:
    entry = Path(__file__).resolve()
    here = entry.parent
    args = parse_args(here)
    config_path = Path(args.config)

    try:
        created_cfg = not config_path.is_file()
        aim_settings = load_aim_settings(config_path, create_if_missing=True)
        aim_settings["enabled"] = 1
        aim_settings["fps"] = max(0, min(360, int(args.fps))) if args.fps is not None else 120
        if created_cfg:
            print(f"[config] created default {config_path}")
        if args.conf is not None:
            aim_settings["conf"] = min(0.95, max(0.05, float(args.conf)))
        validate_aim_settings(aim_settings)
    except ValueError as e:
        raise SystemExit(f"[config] {e}")

    # Elevation is only needed for SendInput.
    if (not args.no_aim and not args.observe_only
            and int(float(aim_settings["enabled"]))):
        ensure_admin(entry)
    enable_hires_timer()
    set_sched_priorities(args.high_priority)

    model = Path(args.model)
    if not model.is_file():
        raise SystemExit(f"missing model: {model}")

    # Launch the built-in Insert-toggled menu in an isolated process (zero GIL contention).
    menu_proc: Optional[subprocess.Popen] = None
    if not args.no_menu:
        menu_proc = _launch_embedded_menu(entry, config_path, crop=args.crop)

    def close_menu() -> None:
        if menu_proc is not None and menu_proc.poll() is None:
            try:
                menu_proc.terminate()
            except Exception:
                pass

    atexit.register(close_menu)

    names = load_names(Path(args.names))
    configured_conf = float(aim_settings["conf"])
    det = YOLOOnnx(str(model), device=args.device,
                   conf=detection_confidence(configured_conf, not args.no_aim),
                   iou=args.iou, keep_cls=None if args.cls < 0 else args.cls)
    print(f"[config] conf={configured_conf:g}; detector threshold={det.conf:g}")
    log_enabled = float(aim_settings.get("log_s", 0)) > 0
    det.prof = log_enabled

    fps0 = int(float(aim_settings["fps"]))
    cfg = CaptureCfg(monitor=args.monitor, crop=args.crop, fps=fps0)

    aim, aim_conf = create_aim(args, aim_settings)
    if aim is not None:
        aim.nominal_dt = (1.0 / cfg.fps) if cfg.fps > 0 else (1.0 / 240.0)

    preview = PreviewWindow(enabled=args.show, no_topmost=args.no_topmost)
    atexit.register(preview.close)

    n, t0, fps = 0, time.perf_counter(), 0.0
    ms_cap = ms_inf = ms_draw = ms_loop = 0.0
    idle_dt = 1.0 / max(1000.0, 3.0 * (cfg.fps if cfg.fps > 0 else 240.0))
    stats = LoopStats(time.perf_counter(), enabled=log_enabled)
    infer_dt = (1.0 / int(cfg.fps)) if cfg.fps > 0 else 0.0
    t_inf = -1e9
    last_grab_t = None
    infer_failures = 0
    infer_error_report_at = 0.0

    # Lightweight hot-reload: poll config.json mtime at most twice per second.
    cfg_mtime_ns = _file_mtime_ns(config_path)
    next_cfg_check = time.perf_counter() + 0.2

    def maybe_reload_config(now: float) -> None:
        nonlocal cfg_mtime_ns, next_cfg_check, aim_settings, aim_conf
        if now < next_cfg_check:
            return
        next_cfg_check = now + 0.2
        mtime = _file_mtime_ns(config_path)
        if mtime == cfg_mtime_ns:
            return
        cfg_mtime_ns = mtime
        try:
            new_s = load_aim_settings(config_path)
            new_s["enabled"] = 1
            new_s["fps"] = max(0, min(360, int(args.fps))) if args.fps is not None else 120
            if args.conf is not None:
                new_s["conf"] = min(0.95, max(0.05, float(args.conf)))
            validate_aim_settings(new_s)
        except Exception as e:
            print(f"[config] reload ignored (invalid {config_path.name}): {e}")
            return

        old_fps = int(float(aim_settings["fps"]))
        new_fps = int(float(new_s["fps"]))
        aim_settings = new_s
        new_conf = float(new_s["conf"])
        det.conf = detection_confidence(new_conf, not args.no_aim)
        new_log_enabled = float(new_s.get("log_s", 0)) > 0
        det.prof = new_log_enabled
        stats.set_enabled(new_log_enabled, now)
        if aim is not None:
            AimAssist.apply_settings(aim, new_s)
            aim_conf = new_conf
        print(f"[config] reloaded {config_path.name} (conf={new_conf:g}, det={det.conf:g})")
        if new_fps != old_fps:
            print(f"[config] fps changed ({old_fps} -> {new_fps}); restart required to apply capture FPS")

    try:
        with ScreenCapture(cfg) as cap:
            capture_hz = cap.capture_fps
            preview.configure_rate(capture_hz, args.preview_fps)
            print(f"model: {model.name} | {det.ep_tag}")
            capture_label = (f"{cap.cam_name} target {capture_hz}"
                             if cap.cam_name is not None else "MSS synchronous")
            infer_label = f"{cfg.fps}" if cfg.fps > 0 else "uncapped"
            print(f"pipeline: sync | capture {capture_label} -> infer {infer_label} | "
                  f"{cap.box[2]}x{cap.box[3]}")
            if aim is not None:
                aim.fg = ForegroundGate(args.target_process, args.target_title, cap.box,
                                        enabled=not args.no_foreground_check,
                                        class_name=args.target_class)
                print(f"[aim] foreground gate: {aim.fg.describe()}")

            idle_reset = False
            while True:
                t_loop = time.perf_counter()
                maybe_reload_config(t_loop)

                # Release GPU and pause only the Python-side capture reader while idle.
                if (aim is not None and not preview.enabled and aim.has_binding()
                        and not aim.hotkey_down()):
                    if not idle_reset:
                        aim.reset_motion()
                        aim.armed = False
                        cap.set_idle(True)
                        stats.enter_idle(t_loop)
                        idle_reset = True
                    time.sleep(0.002)
                    continue
                if idle_reset:
                    cap.set_idle(False)
                    stats.exit_idle(t_loop)
                    t_inf = -1e9
                    last_grab_t = None
                    idle_reset = False

                preview.maybe_set_topmost(t_loop)

                # 仅在 MSS 模式或手动降频推理时节流；DXGI 同频模式直接等新帧唤醒
                need_pace = cap.is_mss or (0 < cfg.fps < capture_hz)
                if need_pace:
                    sync_due = None if last_grab_t is None else (last_grab_t + infer_dt)
                    wait = 0.0 if sync_due is None else sync_due - time.perf_counter()
                    if wait > 0:
                        sleep_s = wait - 0.0004
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)

                t = time.perf_counter()
                # 适当放大等待超时，避免 2ms 反复空转再进 idle sleep；有新帧会立即返回
                grab_timeout = 0.004 if preview.enabled else 0.008
                frame, frame_ts = cap.grab(timeout=grab_timeout)
                grab_t = time.perf_counter()
                grab_ms = (grab_t - t) * 1e3
                ms_cap = ema(ms_cap, grab_ms)
                new_frame = frame is not None
                if new_frame and (grab_t - frame_ts) > 0.120:
                    # Do not infer/control from a stale frame. With provider timestamps
                    # this checks capture age; read-time fallbacks cannot expose hidden driver-side age.
                    frame = None
                    new_frame = False
                if new_frame:
                    last_grab_t = grab_t
                    stats.on_queue_age(max(0.0, (grab_t - frame_ts) * 1e3))
                stats.on_grab(grab_ms, new_frame)

                vis = boxes = scores = classes = None

                if new_frame:
                    staged = frame
                    submit_t = time.perf_counter()
                    if t_inf >= 0.0:
                        stats.on_gap((submit_t - t_inf) * 1e3)
                    t_inf = submit_t
                    try:
                        boxes, scores, classes = det.infer(staged)
                    except Exception as e:
                        infer_failures += 1
                        error_t = time.perf_counter()
                        if infer_failures == 1 or error_t >= infer_error_report_at:
                            print(f"[sync] infer error ({infer_failures} consecutive): {e}")
                            infer_error_report_at = error_t + 1.0
                        boxes, scores, classes = EMPTY_RESULT
                    else:
                        if infer_failures:
                            print(f"[sync] inference recovered after {infer_failures} failures")
                            infer_failures = 0
                    result_t = time.perf_counter()
                    ms_inf = ema(ms_inf, (result_t - submit_t) * 1e3)
                    stats.on_post_grab((result_t - grab_t) * 1e3)
                    stats.on_frame_age((result_t - frame_ts) * 1e3)
                    vis = staged

                # t_act governs retirement; t_obs + t_act governs lead.
                if aim is not None and aim.t_act_ms <= 0.0 and ms_inf > 0:
                    period_ms = 1000.0 / cfg.fps if cfg.fps > 0 else 0.0
                    legacy = min(120.0, max(8.0, ms_inf + 2.7 + period_ms)) / 1e3
                    aim.t_land = legacy
                    aim.t_act = legacy
                    aim.t_obs = 0.0

                if vis is not None and boxes is not None:
                    if aim is not None:
                        aim.step(boxes, scores, vis.shape[1], vis.shape[0], aim_conf,
                                 frame_ts=frame_ts)
                    draw_ms = preview.maybe_render(
                        vis, boxes, scores, classes, names,
                        det.ep_tag, fps, ms_cap, ms_inf, ms_draw, ms_loop, aim=aim,
                    )
                    if draw_ms is not None:
                        ms_draw = ema(ms_draw, draw_ms)
                    n += 1
                    now = time.perf_counter()
                    if now - t0 >= 0.5:
                        fps = n / (now - t0)
                        n, t0 = 0, now

                if aim is not None and vis is None:
                    aim.tick(time.perf_counter())

                if preview.poll_key() in QUIT_KEYS:
                    break
                if not new_frame:
                    d = (t_loop + idle_dt) - time.perf_counter()
                    if d > 0:
                        time.sleep(d)

                log_s = (float(getattr(aim, "log_s", 10.0)) if aim is not None
                         else float(aim_settings.get("log_s", 10.0)))
                stats.report_if_due(time.perf_counter(), log_s, cfg.fps, det, aim,
                                    ts_mode=cap.timestamp_mode)
                ms_loop = ema(ms_loop, (time.perf_counter() - t_loop) * 1e3)
    finally:
        preview.close()
        atexit.unregister(preview.close)
        close_menu()
        atexit.unregister(close_menu)


if __name__ == "__main__":
    try:
        if "--ui" in sys.argv[1:]:
            ui_argv = [a for a in sys.argv[1:] if a != "--ui"]
            ui_main(ui_argv)
        else:
            main()
    except KeyboardInterrupt:
        pass