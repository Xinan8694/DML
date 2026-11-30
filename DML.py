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
import random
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
CROP = 416

AIM_DEFAULTS = {
    # 0 = detect/preview only
    "enabled": 1,
    "fps": 80,           # inference/capture target; 0 = uncapped inference
    "conf": 0.5,

    # HK1: LMB (FOV 27.0%, Sens 2.4, Gain 2.90, Hitbox 14%)
    "hk1": 1,
    "hk1_fov": 27.0,     # % of center-to-corner radius
    "hk1_sens": 2.4,     # px per count
    "hk1_gain": 2.9,     # position-loop gain (0.05..3.0)
    "hk1_aimh": 14,      # aim point, % from box top

    # HK2: None (FOV 1.0%, Sens 0.2, Gain 0.05, Hitbox 0%)
    "hk2": 0,
    "hk2_fov": 1.0,
    "hk2_sens": 0.2,
    "hk2_gain": 0.05,
    "hk2_aimh": 0,

    # HK3: M5 (FOV 100.0%, Sens 0.8, Gain 3.00, Hitbox 11%)
    "hk3": 6,
    "hk3_fov": 100.0,
    "hk3_sens": 0.8,
    "hk3_gain": 3.0,
    "hk3_aimh": 11,

    "tau": 18,           # ms; larger = slower/steadier
    "speed": 8000,       # px/s cap
    "t_act": 12.0,       # ms command->photon; 0 = legacy t_land
    "pause": 0.0,        # ms after kill
    "log_s": 3,          # s between [log] reports
    "rmb_on": 1,         # 0 = off, 1 = auto-trigger RMB when crosshair touches an enemy
    "mmb_on": 0,         # 0 = off, 1 = repeatedly tap MMB while LMB is held >= 200ms
    "lmb_on": 0,         # 0 = off, 1 = auto-trigger LMB when crosshair touches an enemy
    "shift_pause": 0,    # 0 = off, 1 = pause triggerbot for 1.0s after pressing Shift
    "tb_sens": 1.41,     # px per count for triggerbot motion compensation (4K, sens 8, FOV 103)
    "tb_render_ms": 0.0, # ms game-sim -> DXGI-present latency compensated by triggerbot
    "tb_cooldown_ms": 0.0,   # ms min shot interval (0 = hold/instant response without lockout)
    "tb_assist_ms": 0.0,     # ms post-fire hk1 magnetic tracking window after a shot (0 = off)
    "show": 0,           # 0 = off, 1 = enable OpenCV preview window (--show)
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


def detect_monitor_size(monitor: int = 0) -> tuple[int, int]:
    """Return physical (width, height) for the target monitor, falling back to 1080p."""
    try:
        import mss
        with mss.MSS() as sct:
            idx = int(monitor) + 1
            if 1 <= idx < len(sct.monitors):
                m = sct.monitors[idx]
            elif len(sct.monitors) > 1:
                m = sct.monitors[1]
            else:
                m = sct.monitors[0]
            w, h = int(m["width"]), int(m["height"])
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass
    return 1920, 1080


def resolve_crop_and_scale(monitor: int = 0, crop_arg: Optional[int] = None) -> tuple[int, float]:
    """Resolve effective capture crop (default 416 native 1:1) and 1080p monitor height scale."""
    mon_w, mon_h = detect_monitor_size(monitor)
    res_scale = max(1.0, min(3.0, mon_h / 1080.0))
    if crop_arg is None or int(crop_arg) <= 0:
        side = int(CROP)
    else:
        side = int(crop_arg)
    side = max(64, min(side, mon_w, mon_h))
    return side, res_scale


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
    num("tb_sens", 0.1, 20.0)
    num("tb_render_ms", 0.0, 40.0)
    num("tb_cooldown_ms", 0.0, 3000.0)
    num("tb_assist_ms", 0.0, 2000.0)
    rmb_on = num("rmb_on", 0, 1)
    if int(rmb_on) != rmb_on:
        raise ValueError("AIM['rmb_on'] must be 0 or 1")
    mmb_on = num("mmb_on", 0, 1)
    if int(mmb_on) != mmb_on:
        raise ValueError("AIM['mmb_on'] must be 0 or 1")
    lmb_on = num("lmb_on", 0, 1)
    if int(lmb_on) != lmb_on:
        raise ValueError("AIM['lmb_on'] must be 0 or 1")
    shift_pause = num("shift_pause", 0, 1)
    if int(shift_pause) != shift_pause:
        raise ValueError("AIM['shift_pause'] must be 0 or 1")
    show = num("show", 0, 1)
    if int(show) != show:
        raise ValueError("AIM['show'] must be 0 or 1")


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
    for attempt in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.005)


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
    p.add_argument("--crop", type=int, default=None,
                   help="capture crop size in pixels (default 416 = 1:1 native pixels; pass e.g. 832 to widen)")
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
    shell32 = ctypes.WinDLL("shell32")
    shell_execute = shell32.ShellExecuteW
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
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        priority = 0x00000080 if high_priority else 0x00000020
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), priority):
            print("[sched] SetPriorityClass returned failure")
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
        self._btn_packets = None
        self._btn_ptrs: dict[int, object] = {}
        self._mmb_click_arr = None
        self._mmb_click_size = 0
        if sys.platform != "win32":
            return
        try:
            u32 = ctypes.WinDLL("user32")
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
            self._u32 = u32
            self._INPUT = INPUT
            self._sendinput = u32.SendInput
            self._key_state = u32.GetAsyncKeyState
            self._input_size = ctypes.sizeof(INPUT)

            # Pre-allocate immutable per-event button packets so concurrent
            # callers (e.g. main-thread RMB + background-thread MMB) never
            # share mutable ctypes buffers.
            btn_packets = []
            for flag in (0x0002, 0x0004, 0x0008, 0x0010, 0x0020, 0x0040):
                pkt = INPUT()
                pkt.type = 0
                pkt.mi.dwFlags = flag
                btn_packets.append(pkt)
                self._btn_ptrs[flag] = ctypes.byref(pkt)
            self._btn_packets = tuple(btn_packets)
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
        self._input_packet.mi.dx = dx
        self._input_packet.mi.dy = dy
        return int(self._sendinput(1, self._input_ptr, self._input_size))

    def send_lmb(self, down: bool) -> int:
        return self._send_mouse_btn(0x0002 if down else 0x0004)  # LEFTDOWN / LEFTUP

    def send_rmb(self, down: bool) -> int:
        return self._send_mouse_btn(0x0008 if down else 0x0010)  # RIGHTDOWN / RIGHTUP

    def send_mmb(self, down: bool) -> int:
        return self._send_mouse_btn(0x0020 if down else 0x0040)  # MIDDLEDOWN / MIDDLEUP

    def send_mmb_click(self) -> int:
        """Send atomic MIDDLEDOWN + MIDDLEUP in a single SendInput syscall."""
        if not self.ok:
            return 0
        if self._mmb_click_arr is None:
            arr = (self._INPUT * 2)()
            arr[0].type = 0
            arr[0].mi.dwFlags = 0x0020  # MIDDLEDOWN
            arr[1].type = 0
            arr[1].mi.dwFlags = 0x0040  # MIDDLEUP
            self._mmb_click_arr = arr
            self._mmb_click_size = ctypes.sizeof(self._INPUT)
        return int(self._sendinput(2, self._mmb_click_arr, self._mmb_click_size))

    def _send_mouse_btn(self, flags: int) -> int:
        if not self.ok:
            return 0
        ptr = self._btn_ptrs.get(flags)
        if ptr is not None:
            return int(self._sendinput(1, ptr, self._input_size))
        pkt = self._INPUT()
        pkt.type = 0
        pkt.mi.dwFlags = flags
        return int(self._sendinput(1, ctypes.byref(pkt), self._input_size))


class _RawMouseMonitor:
    """Background Win32 WM_INPUT monitor capturing physical mouse deltas only (hDevice != 0).

    Excludes injected SendInput events (hDevice == 0) so AimAssist can compensate
    for manual hand movement in velocity estimation, association, and filtering.
    """

    def __init__(self):
        self.ok = False
        self._lock = threading.Lock()
        self._moves: deque[tuple[float, int, int]] = deque(maxlen=512)
        self._ready = threading.Event()
        self._tid = 0
        self._hwnd = None
        self._wndproc_ref = None
        self._thread: Optional[threading.Thread] = None
        if sys.platform != "win32":
            return
        self._thread = threading.Thread(
            target=self._run, name="raw-mouse-monitor", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=0.5)

    def take_moves(self) -> list[tuple[float, int, int]]:
        if not self.ok:
            return []
        with self._lock:
            if not self._moves:
                return []
            out = list(self._moves)
            self._moves.clear()
            return out

    def clear(self) -> None:
        with self._lock:
            self._moves.clear()

    def close(self) -> None:
        if sys.platform == "win32" and self._tid:
            try:
                u32 = ctypes.WinDLL("user32")
                u32.PostThreadMessageW.argtypes = [
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_ssize_t
                ]
                u32.PostThreadMessageW.restype = ctypes.c_int
                u32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self.ok = False

    def _run(self) -> None:
        from ctypes import wintypes
        WM_INPUT = 0x00FF
        RID_INPUT = 0x10000003
        RIM_TYPEMOUSE = 0
        RIDEV_INPUTSINK = 0x00000100
        HWND_MESSAGE = wintypes.HWND(-3)

        LRESULT = ctypes.c_ssize_t
        WPARAM = ctypes.c_size_t
        LPARAM = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM)

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        class RAWINPUTDEVICE(ctypes.Structure):
            _fields_ = [
                ("usUsagePage", wintypes.USHORT),
                ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD),
                ("hwndTarget", wintypes.HWND),
            ]

        class RAWINPUTHEADER(ctypes.Structure):
            _fields_ = [
                ("dwType", wintypes.DWORD),
                ("dwSize", wintypes.DWORD),
                ("hDevice", wintypes.HANDLE),
                ("wParam", ctypes.c_size_t),
            ]

        class RAWMOUSE(ctypes.Structure):
            _fields_ = [
                ("usFlags", wintypes.USHORT),
                ("ulButtons", wintypes.ULONG),
                ("ulRawButtons", wintypes.ULONG),
                ("lLastX", wintypes.LONG),
                ("lLastY", wintypes.LONG),
                ("ulExtraInformation", wintypes.ULONG),
            ]

        class RAWINPUT(ctypes.Structure):
            _fields_ = [
                ("header", RAWINPUTHEADER),
                ("mouse", RAWMOUSE),
            ]

        u32 = ctypes.WinDLL("user32")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentThreadId.argtypes = []
        k32.GetCurrentThreadId.restype = wintypes.DWORD
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HMODULE
        u32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
        u32.DefWindowProcW.restype = LRESULT
        u32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        u32.RegisterClassExW.restype = wintypes.ATOM
        u32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        u32.CreateWindowExW.restype = wintypes.HWND
        u32.DestroyWindow.argtypes = [wintypes.HWND]
        u32.DestroyWindow.restype = wintypes.BOOL
        u32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        u32.UnregisterClassW.restype = wintypes.BOOL
        u32.RegisterRawInputDevices.argtypes = [
            ctypes.POINTER(RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT
        ]
        u32.RegisterRawInputDevices.restype = wintypes.BOOL
        u32.GetRawInputData.argtypes = [
            wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p,
            ctypes.POINTER(wintypes.UINT), wintypes.UINT,
        ]
        u32.GetRawInputData.restype = wintypes.UINT
        u32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT
        ]
        u32.GetMessageW.restype = wintypes.BOOL
        u32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        u32.DispatchMessageW.restype = LRESULT

        raw_buf = ctypes.create_string_buffer(64)
        raw_ptr = ctypes.cast(raw_buf, ctypes.POINTER(RAWINPUT))
        hdr_size = ctypes.sizeof(RAWINPUTHEADER)
        size_var = wintypes.UINT()

        def wndproc(hwnd, msg, wparam, lparam):
            if msg == WM_INPUT:
                size_var.value = 64
                res = u32.GetRawInputData(
                    wintypes.HANDLE(lparam), RID_INPUT,
                    raw_buf, ctypes.byref(size_var), hdr_size,
                )
                if res != 0xFFFFFFFF and res >= ctypes.sizeof(RAWINPUT):
                    ri = raw_ptr.contents
                    # hDevice != 0 filters out injected SendInput events (hDevice == 0).
                    if (ri.header.dwType == RIM_TYPEMOUSE
                            and ri.header.hDevice
                            and (ri.mouse.usFlags & 0x0001) == 0):
                        dx = int(ri.mouse.lLastX)
                        dy = int(ri.mouse.lLastY)
                        if dx or dy:
                            ts = time.perf_counter()
                            with self._lock:
                                self._moves.append((ts, dx, dy))
                return 0
            return u32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._tid = int(k32.GetCurrentThreadId())
        hinst = k32.GetModuleHandleW(None)
        cls_name = f"DmlRawMouse_{os.getpid()}_{self._tid}"
        self._wndproc_ref = WNDPROC(wndproc)

        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = cls_name

        hwnd = None
        registered = False
        try:
            if not u32.RegisterClassExW(ctypes.byref(wc)):
                self._ready.set()
                return
            registered = True
            hwnd = u32.CreateWindowExW(
                0, cls_name, "", 0, 0, 0, 0, 0, HWND_MESSAGE, None, hinst, None
            )
            if not hwnd:
                self._ready.set()
                return
            self._hwnd = hwnd
            rid = RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd)
            if not u32.RegisterRawInputDevices(
                ctypes.byref(rid), 1, ctypes.sizeof(RAWINPUTDEVICE)
            ):
                self._ready.set()
                return
            self.ok = True
            self._ready.set()

            msg = wintypes.MSG()
            while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                u32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            self._ready.set()
        finally:
            self.ok = False
            if hwnd:
                try:
                    u32.DestroyWindow(hwnd)
                except Exception:
                    pass
            if registered:
                try:
                    u32.UnregisterClassW(cls_name, hinst)
                except Exception:
                    pass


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
        self._win_ok = False
        self._win_check_ts = 0.0
        self._allow_cache_ts = 0.0
        self._allow_cache_val = False
        if not self._requested:
            return
        if sys.platform != "win32":
            self._init_error = "Win32 APIs are unavailable on this platform"
            return
        try:
            from ctypes import wintypes
            self._wintypes = wintypes
            u32 = ctypes.WinDLL("user32")
            k32 = ctypes.WinDLL("kernel32")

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
        now = time.perf_counter()
        if self._allow_cache_ts > 0.0 and (now - self._allow_cache_ts) < 0.003:
            return self._allow_cache_val
        res = self._allow_uncached(now)
        self._allow_cache_ts = now
        self._allow_cache_val = res
        return res

    def _allow_uncached(self, now: float) -> bool:
        hwnd = self._u32.GetForegroundWindow()
        if not hwnd:
            return False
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
            self._cursor_state = True
            return False
        self._cursor_state = False
        return True


def find_highgui_hwnds(win: str, visible_only: bool = True) -> list:
    if sys.platform != "win32":
        return []
    try:
        from ctypes import wintypes
        u32 = ctypes.WinDLL("user32")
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
        dwm = ctypes.WinDLL("dwmapi")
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
        u32 = ctypes.WinDLL("user32")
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


def _pct(sorted_v: list[float], q: float) -> float:
    m = len(sorted_v)
    if m == 0:
        return 0.0
    idx = max(0, min(m - 1, math.ceil(q * m) - 1))
    return sorted_v[idx]


def p50p95(values) -> tuple[float, float]:
    v = sorted(values)
    if not v:
        return 0.0, 0.0
    return _pct(v, 0.50), _pct(v, 0.95)


class LoopStats:
    """One telemetry report per active log_s; excludes idle & report-print time."""

    def __init__(self, now: float, enabled: bool = True, idle: bool = False):
        self._enabled = bool(enabled)
        self._active_start = now
        self._active_s = 0.0
        self._idle = bool(idle)
        self._n_new = 0
        self._n_drop = 0
        self._gap = deque(maxlen=10000)
        self._grab = deque(maxlen=10000)
        self._queue_age = deque(maxlen=10000)
        self._post_grab = deque(maxlen=10000)
        self._frame_age = deque(maxlen=10000)

    def reset(self, now: float, idle: bool = False) -> None:
        self._active_start = now
        self._active_s = 0.0
        self._idle = bool(idle)
        self._n_new = 0
        self._n_drop = 0
        self._gap.clear()
        self._grab.clear()
        self._queue_age.clear()
        self._post_grab.clear()
        self._frame_age.clear()

    def set_enabled(self, enabled: bool, now: float) -> None:
        flag = bool(enabled)
        if flag == self._enabled:
            return
        self._enabled = flag
        self.reset(now, idle=self._idle)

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
        if new_frame:
            self._grab.append(ms)
            self._n_new += 1

    def on_drop(self) -> None:
        if self._enabled:
            self._n_drop += 1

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
                      aim=None, ts_mode: str = "") -> bool:
        if not self._enabled or log_s <= 0:
            return False
        el = self._active_elapsed(now)
        if el < log_s:
            return False

        # Compute steady-state FPS from inter-frame gaps when available so short
        # tap-fire bursts (fencepost effect) do not artificially inflate fps above cap.
        if self._gap:
            mean_gap_ms = sum(self._gap) / len(self._gap)
            cf = 1000.0 / max(1e-3, mean_gap_ms)
        else:
            cf = self._n_new / max(1e-6, el)
        inf_str = ""
        run_busy_ms = 0.0
        if det.prof:
            st = det.prof_take()
            if st["run"]:
                run_busy_ms = st["run_ms"]
                cols = []
                for k, v in (("pre", st["pre"]), ("run", st["run"]), ("dec", st["dec"])):
                    cols.append(f"{k} {_pct(v, 0.50):.2f}/{_pct(v, 0.95):.2f}")
                inf_str = "  " + "  ".join(cols) + " ms"

        lines = []
        if cf > 0:
            _tgt = f"/{fps_cap}" if fps_cap > 0 else ""
            duty = 100.0 * run_busy_ms / max(1.0, el * 1000.0)
            lines.append(f"[log] fps {cf:.0f}{_tgt}{inf_str}  duty {duty:.0f}%")

            if self._grab or self._gap or self._post_grab or self._frame_age:
                if self._gap:
                    gap50, gap95 = p50p95(self._gap)
                    gap_part = f"gap {gap50:.2f}/{gap95:.2f}"
                else:
                    gap_part = "gap -/-"
                grab50, grab95 = p50p95(self._grab)
                q50, q95 = p50p95(self._queue_age)
                e2e50, e2e95 = p50p95(self._frame_age)
                age_label = f"e2e({ts_mode})" if ts_mode else "e2e"
                drop_part = f"  drop {self._n_drop}" if self._n_drop else ""
                lines.append(
                    f"[tim] {gap_part}  grab {grab50:.2f}/{grab95:.2f}"
                    f"  qAge {q50:.2f}/{q95:.2f}"
                    f"  {age_label} {e2e50:.2f}/{e2e95:.2f} ms{drop_part}"
                )
            if aim is not None:
                st = aim.stats_take()
                if st["n"]:
                    lines.append(
                        f"[aim] t_act {st['t_act']:.1f}  t_obs {st['t_obs']:.1f} ms"
                        f"  |e| {st['e']:.2f} px  cmd {st['cmd']:.2f} cnt/f"
                        f"  n {st['n']}"
                    )
                tb = aim.tb_stats_take()
                if tb["n"]:
                    edge_str = f"{tb['edge']:.1f} px" if tb["edge_n"] else "-"
                    lines.append(
                        f"[tb ] shots {tb['n']} (yolo {tb['yolo_mask']} / fast {tb['fast_mask']} / rect {tb['yolo_rect']})"
                        f"  age {tb['age']:.1f} ms  edge {edge_str}"
                        f"  mdx {tb['mdx']:.1f}  lead {tb['lead']:.1f} px  cap {tb['cap']}"
                    )
        elif aim is not None:
            aim.stats_take()
            aim.tb_stats_take()

        if lines:
            print("\n".join(lines), flush=True)

        # Reset active clock AFTER sorting/printing so report overhead does not
        # bias the next window's fps/duty measurements.
        self.reset(time.perf_counter(), idle=self._idle)
        return bool(lines)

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
            # Scale regression window with frame period so 80Hz keeps ~3-4 samples
            # (same smoothing depth as 24ms @ 120Hz) without degenerating to 2-point diff.
            win_s = max(0.024, min(0.045, 3.0 * dt))
            while len(samples) > 3 and frame_ts - samples[1][0] >= win_s:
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
        tc = max(0.012, 4.8 * tau / max(gain, 0.001))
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

        self._resized = np.empty((IMGSZ, IMGSZ, 3), np.uint8)
        self._planes = [np.empty((IMGSZ, IMGSZ), np.uint8) for _ in range(3)]
        self._box_scale = None
        self._box_shape = None
        self._layout: Optional[str] = None  # "nms" | "raw" | "raw_t"
        self.prof = False
        self._p: dict = {k: deque(maxlen=10000) for k in ("pre", "run", "dec")}
        self._run_ms = 0.0
        self._io_binding = None
        self._in_ort = None
        self._out_buf = None
        self._out_ort = None

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_mem_pattern = False
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        try:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass
        so.log_severity_level = 3
        self.session = ort.InferenceSession(model, so, providers=providers(device))
        in_meta = self.session.get_inputs()[0]
        self.input = in_meta.name
        in_dtype = np.float16 if in_meta.type == "tensor(float16)" else np.float32
        self._blob = np.empty((1, 3, IMGSZ, IMGSZ), in_dtype)
        self._scale = in_dtype(1.0 / 255.0)
        out_metas = self.session.get_outputs()
        self.outputs = [o.name for o in out_metas]
        ep = self.session.get_providers()[0]
        self.ep_tag = ep_tag(ep, device)
        warmup = self.session.run(
            self.outputs, {self.input: np.zeros((1, 3, IMGSZ, IMGSZ), in_dtype)}
        )[0]
        if warmup.size:
            self._detect_layout(warmup)
        if len(out_metas) == 1:
            out_shape = out_metas[0].shape
            if (len(out_shape) == warmup.ndim
                    and all(isinstance(d, int) and d > 0 for d in out_shape)
                    and tuple(out_shape) == tuple(warmup.shape)):
                try:
                    self._out_buf = np.empty(warmup.shape, dtype=warmup.dtype)
                    self._in_ort = ort.OrtValue.ortvalue_from_numpy(self._blob)
                    self._out_ort = ort.OrtValue.ortvalue_from_numpy(self._out_buf)
                    iob = self.session.io_binding()
                    iob.bind_ortvalue_input(self.input, self._in_ort)
                    iob.bind_ortvalue_output(self.outputs[0], self._out_ort)
                    self.session.run_with_iobinding(iob)
                    self._io_binding = iob
                except Exception:
                    self._io_binding = None
                    self._in_ort = None
                    self._out_buf = None
                    self._out_ort = None

    def infer(self, bgr):
        prof = self.prof
        t0 = time.perf_counter() if prof else 0.0
        h, w = bgr.shape[:2]
        if h == IMGSZ and w == IMGSZ:
            r = bgr
        else:
            interp = cv2.INTER_AREA if (w > IMGSZ or h > IMGSZ) else cv2.INTER_LINEAR
            cv2.resize(bgr, (IMGSZ, IMGSZ), dst=self._resized, interpolation=interp)
            r = self._resized
        cv2.split(r, mv=self._planes)
        b, g, rr = self._planes
        blob = self._blob
        np.multiply(rr, self._scale, out=blob[0, 0])
        np.multiply(g, self._scale, out=blob[0, 1])
        np.multiply(b, self._scale, out=blob[0, 2])
        t1 = time.perf_counter() if prof else 0.0
        if self._io_binding is not None:
            self._io_binding.bind_ortvalue_input(self.input, self._in_ort)
            self.session.run_with_iobinding(self._io_binding)
            pred = self._out_buf
        else:
            pred = self.session.run(self.outputs, {self.input: blob})[0]
        t2 = time.perf_counter() if prof else 0.0
        boxes, scores, classes = self._decode(pred)
        if boxes.size and (w != IMGSZ or h != IMGSZ):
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

        # raw_t YOLO output: [4 + num_classes, N] — filter along contiguous rows
        # before transposing only the few surviving candidate columns.
        if layout == "raw_t":
            if self.keep_cls is not None and (4 + self.keep_cls) < pred.shape[0]:
                scores_row = pred[4 + self.keep_cls]
                hit = np.flatnonzero(scores_row >= self.conf)
                if not hit.size:
                    return EMPTY_RESULT
                xywh = np.ascontiguousarray(pred[:4, hit].T, dtype=np.float32)
                scores = scores_row[hit].astype(np.float32, copy=False)
                classes = np.full(scores.shape, self.keep_cls, dtype=np.int32)
            else:
                cls = pred[4:, :]
                scores_all = cls.max(0)
                hit = np.flatnonzero(scores_all >= self.conf)
                if not hit.size:
                    return EMPTY_RESULT
                xywh = np.ascontiguousarray(pred[:4, hit].T, dtype=np.float32)
                scores = scores_all[hit].astype(np.float32, copy=False)
                classes = cls[:, hit].argmax(0).astype(np.int32)
                if self.keep_cls is not None:
                    cm = classes == self.keep_cls
                    if not cm.any():
                        return EMPTY_RESULT
                    xywh, scores, classes = xywh[cm], scores[cm], classes[cm]
        else:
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

        if xywh.shape[0] > 1:
            idx = _nms(xywh, scores, classes, self.conf, self.iou,
                       single_cls=self.keep_cls is not None)
            if not idx.size:
                return EMPTY_RESULT
            xywh = xywh[idx]
            scores = scores[idx]
            classes = classes[idx]

        boxes = np.empty_like(xywh, dtype=np.float32)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] * 0.5
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] * 0.5
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] * 0.5
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] * 0.5
        return boxes, scores, classes


def _ow_red_outline_mask(roi_bgr):
    """Extract Overwatch enemy red/crimson outline pixels (tolerant of snow, dark maps & TAA blur)."""
    if roi_bgr.dtype == np.uint8 and roi_bgr.ndim == 3 and roi_bgr.shape[2] >= 3:
        b, g, r = cv2.split(roi_bgr)
        mx = cv2.max(g, b)
        m = r >= 105
        m &= cv2.subtract(r, mx) >= 26
        m &= cv2.subtract(r, g) >= 34
        m &= cv2.subtract(g, b) <= 32
        return m
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)
    mx = np.maximum(g, b)
    return (r >= 105) & ((r - mx) >= 26) & ((r - g) >= 34) & (b >= g - 32)


_MORPH_OPEN_2 = np.ones((2, 2), np.uint8) if not _UI_MODE else None
_MORPH_ELLIPSE_CACHE: dict[tuple[int, int], object] = {}


def _get_ellipse_kernel(w: int, h: int):
    key = (w, h)
    k = _MORPH_ELLIPSE_CACHE.get(key)
    if k is None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, key)
        _MORPH_ELLIPSE_CACHE[key] = k
    return k


def _tb_core_radius(bw: float, bh: float, res_scale: float = 1.0) -> int:
    """Required interior clearance (px) around crosshair on initial trigger; 0 preserves tiny targets."""
    if min(bw, bh) < 36.0 * res_scale:
        return 0
    return max(1, min(int(round(2.0 * res_scale)), int(round(min(bw, bh) * 0.015))))


def _tb_mask_hit(mask, mx: int, my: int, holding: bool, core_r: int = 0) -> bool:
    """Check whether crosshair falls inside silhouette (or 3x3 hold tolerance / core clearance)."""
    mh, mw = mask.shape
    if holding:
        x_lo, x_hi = max(0, mx - 1), min(mw, mx + 2)
        y_lo, y_hi = max(0, my - 1), min(mh, my + 2)
        return bool(x_lo < x_hi and y_lo < y_hi and np.any(mask[y_lo:y_hi, x_lo:x_hi]))
    if not (0 <= mx < mw and 0 <= my < mh and mask[my, mx] > 0):
        return False
    if core_r <= 0:
        return True
    if not (core_r <= mx < mw - core_r and core_r <= my < mh - core_r):
        return False
    return bool(
        mask[my, mx - core_r] > 0
        and mask[my, mx + core_r] > 0
        and mask[my - core_r, mx] > 0
        and mask[my + core_r, mx] > 0
    )


def _draw_core_capsule(h: int, w: int, rx1: int, ry1: int,
                       x1: float, y1: float, x2: float, y2: float,
                       bottom_cropped: bool = False,
                       top_cropped: bool = False):
    """Build a compact head + upper-torso elliptical core strictly inside [x1, y1, x2, y2]."""
    core = np.zeros((h, w), dtype=np.uint8)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    bx = 0.5 * (x1 + x2)
    ar = bw / bh
    wide = min(1.0, max(0.0, (ar - 0.55) / 0.35))
    cx_roi = int(round(bx)) - rx1

    if not (top_cropped and not bottom_cropped):
        if bottom_cropped:
            head_cy = y1 + 0.18 * bh
            head_ry = max(2, int(round(0.12 * bh)))
            head_rx = max(2, int(round((0.15 + 0.08 * wide) * bw)))
        else:
            head_cy = y1 + 0.135 * bh
            head_ry = max(2, int(round(0.085 * bh)))
            head_rx = max(2, int(round((0.14 + 0.08 * wide) * bw)))
        cv2.ellipse(core, (cx_roi, int(round(head_cy)) - ry1),
                    (head_rx, head_ry), 0, 0, 360, 255, -1)

    if top_cropped and not bottom_cropped:
        torso_cy = y1 + 0.37 * bh
        torso_ry = max(3, int(round(0.31 * bh)))
        torso_rx = max(3, int(round((0.22 + 0.11 * wide) * bw)))
    elif bottom_cropped:
        torso_cy = y1 + 0.55 * bh
        torso_ry = max(3, int(round(0.31 * bh)))
        torso_rx = max(3, int(round((0.22 + 0.11 * wide) * bw)))
    else:
        torso_cy = y1 + 0.37 * bh
        torso_ry = max(3, int(round(0.19 * bh)))
        torso_rx = max(3, int(round((0.21 + 0.11 * wide) * bw)))
    cv2.ellipse(core, (cx_roi, int(round(torso_cy)) - ry1),
                (torso_rx, torso_ry), 0, 0, 360, 255, -1)

    bx1 = max(0, min(w, int(math.ceil(x1)) - rx1))
    by1 = max(0, min(h, int(math.ceil(y1)) - ry1))
    bx2 = max(0, min(w, int(math.floor(x2)) - rx1))
    by2 = max(0, min(h, int(math.floor(y2)) - ry1))
    if bx1 > 0:
        core[:, :bx1] = 0
    if bx2 < w:
        core[:, bx2:] = 0
    if by1 > 0:
        core[:by1, :] = 0
    if by2 < h:
        core[by2:, :] = 0
    return core


def build_enemy_silhouette(frame_bgr, box, query_pt: Optional[tuple[int, int]] = None,
                           holding: bool = False, clip_to_box: bool = True,
                           res_scale: float = 1.0,
                           clip_margin: Optional[tuple[int, int, int]] = None,
                           allow_core_fusion: bool = True):
    """Build stable, pixel-accurate interior body mask from Overwatch's enemy red outline.

    Uses horizontal valid-span interpolation + 5-tap median edge smoothing + torso row-width
    outlier clamping + parity-free open-floor leg-gap carving + optional compact upper-body
    capsule fusion when fire/VFX/broken outlines wash out head/chest edges.
    Expanded ROI is used to capture outer red edges cleanly, then clipped strictly inside
    [x1, y1, x2, y2] when clip_to_box=True or within clip_margin=(mx, m_top, m_bot) when given.
    When query_pt=(qx, qy) is given (fast trigger-only path), exits early before
    connected-component cleanup if the query pixel is already outside the eroded mask.
    Returns (rx1, ry1, rx2, ry2, mask_u8) or None if outline signal is too weak / miss.
    """
    if frame_bgr is None:
        return None
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    # Tighten ROI padding to avoid pulling adjacent enemies, red-X icons, or trailing ribbons.
    px = max(3, min(int(round(12 * res_scale)), int(round(bw * 0.08))))
    py = max(2, min(int(round(8 * res_scale)), int(round(bh * 0.04))))
    if not clip_to_box and clip_margin is not None:
        px = max(px, int(clip_margin[0]))
        py = max(py, int(clip_margin[1]), int(clip_margin[2]))
    rx1 = max(0, int(math.floor(x1)) - px)
    ry1 = max(0, int(math.floor(y1)) - py)
    rx2 = min(fw, int(math.ceil(x2)) + px)
    ry2 = min(fh, int(math.ceil(y2)) + py)
    w, h = rx2 - rx1, ry2 - ry1
    if h < 10 or w < 6:
        return None

    ds = 2 if (res_scale >= 1.5 and min(w, h) >= 80) else 1
    if ds == 2:
        roi = frame_bgr[ry1:ry2:2, rx1:rx2:2]
        hw, ww = roi.shape[:2]
        s_w = res_scale * 0.5
        bx1_f, by1_f = (x1 - rx1) * 0.5, (y1 - ry1) * 0.5
        bx2_f, by2_f = (x2 - rx1) * 0.5, (y2 - ry1) * 0.5
        bw_w, bh_w = bw * 0.5, bh * 0.5
        cm_w = (
            (int(round(clip_margin[0] * 0.5)),
             int(round(clip_margin[1] * 0.5)),
             int(round(clip_margin[2] * 0.5)))
            if clip_margin is not None else None
        )
    else:
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        hw, ww = h, w
        s_w = res_scale
        bx1_f, by1_f = x1 - rx1, y1 - ry1
        bx2_f, by2_f = x2 - rx1, y2 - ry1
        bw_w, bh_w = bw, bh
        cm_w = clip_margin

    red = _ow_red_outline_mask(roi)
    red_cnt = int(np.count_nonzero(red))
    min_red = max(10 if ds == 1 else 4, int(min(0.010 * hw * ww, 0.28 * (hw + ww) * s_w)))
    if red_cnt < min_red:
        return None

    # Remove 1px isolated speckles & close TAA/motion-blur breaks along the outline.
    red_u8 = red.astype(np.uint8) * 255
    k3 = _get_ellipse_kernel(3, 3)
    k_close = (
        _get_ellipse_kernel(5, 5)
        if (s_w >= 1.5 and min(hw, ww) >= 60)
        else k3
    )
    if min(hw, ww) >= 24:
        red_u8 = cv2.morphologyEx(red_u8, cv2.MORPH_OPEN, _MORPH_OPEN_2)
    rm = cv2.morphologyEx(red_u8, cv2.MORPH_CLOSE, k_close) > 0

    # Handle capture-frame left/right & top/bottom border clipping.
    has_row_raw = rm.any(axis=1)
    has_col_raw = rm.any(axis=0)
    bx1_rel = max(0, int(round(bx1_f)))
    bx2_rel = min(ww, int(round(bx2_f)))
    by1_rel = max(0, int(round(by1_f)))
    by2_rel = min(hw, int(round(by2_f)))
    edge_thr = 4.0 * res_scale
    if x1 <= edge_thr and rx1 == 0:
        clip_rows = has_row_raw.copy()
        clip_rows[:by1_rel] = False
        clip_rows[by2_rel:] = False
        rm[clip_rows, 0] = True
    if x2 >= fw - edge_thr and rx2 == fw:
        clip_rows = has_row_raw.copy()
        clip_rows[:by1_rel] = False
        clip_rows[by2_rel:] = False
        rm[clip_rows, ww - 1] = True
    if y1 <= edge_thr and ry1 == 0:
        clip_cols = has_col_raw.copy()
        clip_cols[:bx1_rel] = False
        clip_cols[bx2_rel:] = False
        rm[0, clip_cols] = True
    if y2 >= fh - edge_thr and ry2 == fh:
        clip_cols = has_col_raw.copy()
        clip_cols[:bx1_rel] = False
        clip_cols[bx2_rel:] = False
        rm[hw - 1, clip_cols] = True

    # Step 1: Solid row-wise span fill with one-sided-break interpolation + median edge smoothing.
    has_row = rm.any(axis=1)
    first_x = np.argmax(rm, axis=1).astype(np.float32)
    last_x = (ww - 1 - np.argmax(rm[:, ::-1], axis=1)).astype(np.float32)
    row_span = last_x - first_x
    raw_ys = np.flatnonzero(has_row)
    if len(raw_ys) < 4:
        return None
    y_top, y_bot = int(raw_ys[0]), int(raw_ys[-1])
    hero_h = max(1, y_bot - y_top)

    # Reject rows where one side's red outline temporarily dropped out (narrow 0..3px span),
    # especially across the torso/chest, and interpolate them smoothly from neighboring rows.
    min_span = np.full(hw, max(3.0 if ds == 1 else 1.5, 0.08 * bw_w), dtype=np.float32)
    mid_lo = y_top + int(round(hero_h * 0.16))
    mid_hi = y_top + int(round(hero_h * 0.88))
    min_span[mid_lo:mid_hi] = max(5.0 if ds == 1 else 2.5, 0.20 * bw_w)
    valid_ys = np.flatnonzero(has_row & (row_span >= min_span))
    if len(valid_ys) < 4:
        valid_ys = raw_ys
    y_top, y_bot = int(valid_ys[0]), int(valid_ys[-1])
    all_y = np.arange(y_top, y_bot + 1)
    fx_i = np.interp(all_y, valid_ys, first_x[valid_ys]).astype(np.float32)
    lx_i = np.interp(all_y, valid_ys, last_x[valid_ys]).astype(np.float32)
    if len(all_y) >= 5:
        fx_s = cv2.medianBlur(fx_i.reshape(-1, 1), 5).ravel()
        lx_s = cv2.medianBlur(lx_i.reshape(-1, 1), 5).ravel()
    else:
        fx_s, lx_s = fx_i, lx_i

    # Trim extreme horizontal spikes (gun barrels / red-X lines) relative to torso width.
    t_lo = int(round(0.18 * len(all_y)))
    t_hi = int(round(0.75 * len(all_y)))
    t_slice = slice(t_lo, t_hi) if (t_hi - t_lo) >= 4 else slice(None)
    cx_med = float(np.median(0.5 * (fx_s[t_slice] + lx_s[t_slice])))
    hw_med = float(np.median(0.5 * (lx_s[t_slice] - fx_s[t_slice])))
    if hw_med >= (4.0 if ds == 1 else 2.0):
        wide_rows = (lx_s - fx_s) > (3.1 * hw_med)
        if np.any(wide_rows):
            fx_s = fx_s.copy()
            lx_s = lx_s.copy()
            fx_s[wide_rows] = np.maximum(fx_s[wide_rows], cx_med - 1.45 * hw_med)
            lx_s[wide_rows] = np.minimum(lx_s[wide_rows], cx_med + 1.45 * hw_med)

    mask = np.zeros((hw, ww), dtype=bool)
    xs = np.arange(ww)[None, :]
    mask[y_top:y_bot + 1, :] = (xs >= fx_s[:, None]) & (xs <= lx_s[:, None])

    bottom_cropped = (fh > 0 and y2 >= fh - edge_thr)
    top_cropped = (fh > 0 and y1 <= edge_thr)

    # Step 2: Monotone vertical visibility carving over horizontally-sealed red outline wall.
    # Sideways occlusion breaks (e.g., own first-person gun covering a leg/coat side) can NEVER
    # leak into the body interior because body pixels still have red outline below/above them,
    # while open inverted-V leg/ankle triangles, under-cape space, foreground-gun corners, and
    # above-shoulder V-pockets are carved cleanly with zero horizontal zebra stripes.
    seal_w = 7 if min(hw, ww) >= 110 else 5
    seal_h = 5 if min(hw, ww) >= 110 else 3
    k_seal = _get_ellipse_kernel(seal_w, seal_h)
    rm_wall = cv2.morphologyEx(rm.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_seal) > 0

    y_leg_start = y_top + int(round((y_bot - y_top) * 0.46))
    if not bottom_cropped and y_leg_start < hw - 1:
        has_red_below = np.maximum.accumulate(rm_wall[::-1, :], axis=0)[::-1, :]
        floor_air = ~has_red_below[y_leg_start:hw, :]
        lower_mask = mask[y_leg_start:hw, :]
        lower_area = int(np.count_nonzero(lower_mask))
        carved_area = int(np.count_nonzero(lower_mask & floor_air))
        if (lower_area > 0 and carved_area <= int(0.78 * lower_area)
                and (lower_area - carved_area) >= max(16 if ds == 1 else 4, int(0.18 * lower_area))):
            mask[y_leg_start:hw, :] &= ~floor_air

    y_head_end = y_top + int(round((y_bot - y_top) * 0.28))
    if not top_cropped and y_head_end > 1:
        has_red_above = np.maximum.accumulate(rm_wall, axis=0)
        top_air = ~has_red_above[0:y_head_end, :]
        cx_roi = int(round(0.5 * (bx1_f + bx2_f)))
        head_guard_hw = max(2 if ds == 1 else 1, int(round(0.12 * bw_w)))
        hg_x1 = max(0, cx_roi - head_guard_hw)
        hg_x2 = min(ww, cx_roi + head_guard_hw + 1)
        hg_y1 = max(0, int(round(by1_f + 0.05 * bh_w)))
        if hg_x1 < hg_x2 and hg_y1 < y_head_end:
            top_air[hg_y1:y_head_end, hg_x1:hg_x2] = False
        top_mask = mask[0:y_head_end, :]
        top_area = int(np.count_nonzero(top_mask))
        carved_top = int(np.count_nonzero(top_mask & top_air))
        if top_area > 0 and carved_top <= int(0.65 * top_area):
            mask[0:y_head_end, :] &= ~top_air

    mask_closed = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k3)

    # Adaptive size-based erosion: keep distant small heads intact while stripping thicker 4K close-range halo.
    max_erode = max(2 if ds == 1 else 1, int(round(3.0 * s_w)))
    erode_r = max(1, min(max_erode, int(round(min(bw_w, bh_w) * 0.042))))
    ek = _get_ellipse_kernel(erode_r * 2 + 1, erode_r * 2 + 1)
    mask_u8 = cv2.erode(mask_closed, ek, iterations=1)
    if erode_r > 1 and not np.any(mask_u8):
        mask_u8 = cv2.erode(mask_closed, k3, iterations=1)

    # Keep the final silhouette inside the YOLO bounding box (or tight clip_margin for inter-frame fast_trigger).
    if clip_to_box:
        bx1 = max(0, min(ww, int(math.ceil(bx1_f))))
        by1 = max(0, min(hw, int(math.ceil(by1_f))))
        bx2 = max(0, min(ww, int(math.floor(bx2_f))))
        by2 = max(0, min(hw, int(math.floor(by2_f))))
        if bx1 > 0:
            mask_u8[:, :bx1] = 0
        if bx2 < ww:
            mask_u8[:, bx2:] = 0
        if by1 > 0:
            mask_u8[:by1, :] = 0
        if by2 < hw:
            mask_u8[by2:, :] = 0
    elif cm_w is not None:
        mx_pad, my_top_pad, my_bot_pad = cm_w
        bx1 = max(0, min(ww, int(math.floor(bx1_f)) - int(mx_pad)))
        by1 = max(0, min(hw, int(math.floor(by1_f)) - int(my_top_pad)))
        bx2 = max(0, min(ww, int(math.ceil(bx2_f)) + int(mx_pad)))
        by2 = max(0, min(hw, int(math.ceil(by2_f)) + int(my_bot_pad)))
        if bx1 > 0:
            mask_u8[:, :bx1] = 0
        if bx2 < ww:
            mask_u8[:, bx2:] = 0
        if by1 > 0:
            mask_u8[:by1, :] = 0
        if by2 < hw:
            mask_u8[by2:, :] = 0

    def _fuse_core(cur_u8):
        core_mask = _draw_core_capsule(
            hw, ww, 0, 0, bx1_f, by1_f, bx2_f, by2_f,
            bottom_cropped=bottom_cropped, top_cropped=top_cropped,
        )
        core_area = int(np.count_nonzero(core_mask))
        if core_area > 0:
            coverage = int(np.count_nonzero(cur_u8 & core_mask)) / core_area
            if coverage < 0.55:
                return cv2.bitwise_or(cur_u8, core_mask)
        return cur_u8

    # Fast early-reject when only testing a single trigger pixel (skips CC & unused core fusion on misses).
    # Returns (rx1, ry1, rx2, ry2, None) to signal "valid red outline built, pixel missed"
    # so caller does not fall back to geometric rects on a clean silhouette miss.
    if query_pt is not None:
        mx_w = (query_pt[0] - rx1) // ds
        my_w = (query_pt[1] - ry1) // ds
        core_r_w = _tb_core_radius(bw, bh, res_scale) // ds
        hit_q = _tb_mask_hit(mask_u8, mx_w, my_w, holding, core_r_w)
        if not hit_q and allow_core_fusion and clip_to_box:
            mask_u8 = _fuse_core(mask_u8)
            hit_q = _tb_mask_hit(mask_u8, mx_w, my_w, holding, core_r_w)
        if not hit_q:
            return rx1, ry1, rx2, ry2, None
    elif allow_core_fusion and clip_to_box:
        mask_u8 = _fuse_core(mask_u8)

    # Drop tiny disconnected floor/shoe artifacts; keep only components >= 15% of main body.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_a = int(areas.max())
    min_cc_area = max(16 if ds == 1 else 4, int(0.06 * bw_w * bh_w))
    if max_a < min_cc_area:
        return None
    if num > 2:
        keep_thr = max(16 if ds == 1 else 4, int(0.15 * max_a))
        if query_pt is not None:
            if holding:
                x_lo, x_hi = max(0, mx_w - 1), min(ww, mx_w + 2)
                y_lo, y_hi = max(0, my_w - 1), min(hw, my_w + 2)
                patch = labels[y_lo:y_hi, x_lo:x_hi]
                valid_cc = any(
                    lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] >= keep_thr
                    for lbl in np.unique(patch)
                )
            else:
                lbl = int(labels[my_w, mx_w]) if (0 <= mx_w < ww and 0 <= my_w < hw) else 0
                valid_cc = lbl > 0 and int(stats[lbl, cv2.CC_STAT_AREA]) >= keep_thr
                if valid_cc and core_r_w > 0:
                    for py_c, px_c in (
                        (my_w, mx_w - core_r_w),
                        (my_w, mx_w + core_r_w),
                        (my_w - core_r_w, mx_w),
                        (my_w + core_r_w, mx_w),
                    ):
                        if not (0 <= px_c < ww and 0 <= py_c < hw):
                            valid_cc = False
                            break
                        nlbl = int(labels[py_c, px_c])
                        if nlbl <= 0 or int(stats[nlbl, cv2.CC_STAT_AREA]) < keep_thr:
                            valid_cc = False
                            break
            if not valid_cc:
                return rx1, ry1, rx2, ry2, None
        else:
            clean = np.zeros_like(mask_u8)
            for i in range(1, num):
                if stats[i, cv2.CC_STAT_AREA] >= keep_thr:
                    clean[labels == i] = 255
            mask_u8 = clean
    if ds == 2:
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
    return rx1, ry1, rx2, ry2, mask_u8


def filter_nameplates(frame_bgr, boxes, scores, classes, res_scale: float = 1.0):
    """Filter out red overhead enemy nameplate/healthbar false positives before Aim & Triggerbot."""
    n = len(boxes) if boxes is not None else 0
    if n == 0:
        return boxes, scores, classes

    fh, fw = (frame_bgr.shape[:2] if frame_bgr is not None else (0, 0))
    bw = np.maximum(1.0, boxes[:, 2] - boxes[:, 0])
    bh = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
    bx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    area = bw * bh
    ar = bw / bh

    s = max(1.0, float(res_scale))
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        # Layer 1: Small flat box floating directly above a much larger body box.
        if ar[i] >= 1.05 and bh[i] <= 56.0 * s:
            y2_i = float(boxes[i, 3])
            bx_i = float(bx[i])
            area_i = float(area[i])
            bh_i = float(bh[i])
            for j in range(n):
                if j == i:
                    continue
                if area[j] < 2.2 * area_i or bh[j] < 1.5 * bh_i:
                    continue
                if abs(bx_i - float(bx[j])) > 0.65 * float(bw[j]):
                    continue
                gap = float(boxes[j, 1]) - y2_i
                if -6.0 * s <= gap <= max(90.0 * s, 1.15 * float(bh[j])):
                    keep[i] = False
                    break
            if not keep[i]:
                continue

        # Layer 2 & 3: Standalone flat short bar filled with red text/healthbar pixels.
        if ar[i] >= 1.30 and bh[i] <= 48.0 * s:
            is_red_text = False
            if frame_bgr is not None and fh > 0 and fw > 0:
                x1 = max(0, int(math.floor(float(boxes[i, 0]))))
                y1 = max(0, int(math.floor(float(boxes[i, 1]))))
                x2 = min(fw, int(math.ceil(float(boxes[i, 2]))))
                y2 = min(fh, int(math.ceil(float(boxes[i, 3]))))
                if x2 - x1 >= 6 and y2 - y1 >= 4:
                    roi = frame_bgr[y1:y2, x1:x2]
                    red = _ow_red_outline_mask(roi)
                    rh, rw = red.shape
                    cy1, cy2 = int(rh * 0.2), max(int(rh * 0.2) + 1, int(rh * 0.8))
                    cx1, cx2 = int(rw * 0.2), max(int(rw * 0.2) + 1, int(rw * 0.8))
                    center_red = float(red[cy1:cy2, cx1:cx2].mean())
                    if center_red >= 0.14:
                        is_red_text = True
            if is_red_text or (ar[i] >= 1.55 and bh[i] <= 38.0 * s and float(scores[i]) < 0.85):
                keep[i] = False

    if keep.all():
        return boxes, scores, classes
    if not keep.any():
        return EMPTY_RESULT
    return boxes[keep], scores[keep], classes[keep]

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
        self._sync_dxgi = False
        self._dxgi_event_ok = False
        self._dxgi_api = None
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
        # Prefer on-demand synchronous DXcam grab (zero queue/timer lag) when
        # available; fall back to threaded DXGI or MSS.
        if self._start_dxgi_sync("dxcam", self._region):
            return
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

    @property
    def is_sync_dxgi(self) -> bool:
        return self._sync_dxgi

    @property
    def has_blocking_dxgi(self) -> bool:
        return bool(self._sync_dxgi and self._dxgi_event_ok)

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

    def _start_dxgi_sync(self, name: str, region: tuple[int, int, int, int]) -> bool:
        cam = None
        try:
            cam = __import__(name).create(output_idx=self.cfg.monitor,
                                          output_color="BGR", max_buffer_len=2)
            # Probe on-demand grab signature once at startup.
            cam.grab(region=region, copy=False, new_frame_only=False)
            self._cam = cam
            self._cam_name = name
            self._sync_dxgi = True
            self._init_dxgi_event_wait()
            return True
        except Exception as e:
            if cam is not None:
                self._stop_cam(cam)
            return False

    def _init_dxgi_event_wait(self) -> None:
        self._dxgi_event_ok = False
        self._dxgi_api = None
        cam = self._cam
        dup = getattr(cam, "_duplicator", None)
        if cam is None or dup is None:
            return
        req_cam = (
            "_multithread_guard",
            "_copy_region_to_stage",
            "_process_staging_frame",
            "_release_frame_if_late_release",
            "_recover_output",
        )
        req_dup = ("duplicator", "release_frame", "performance_frequency", "_frame_held")
        if not all(hasattr(cam, a) for a in req_cam) or not all(hasattr(dup, a) for a in req_dup):
            return
        try:
            from comtypes import COMError
            from dxcam.core.dxgi_duplicator import (
                DXGI_OUTDUPL_FRAME_INFO,
                IDXGIResource,
                ID3D11Texture2D,
                DXGI_ERROR_WAIT_TIMEOUT_U32,
                com_error_hresult_u32,
                is_transient_hresult,
                DXGITransientContext,
            )
            self._dxgi_api = {
                "COMError": COMError,
                "FRAME_INFO": DXGI_OUTDUPL_FRAME_INFO,
                "IDXGIResource": IDXGIResource,
                "ID3D11Texture2D": ID3D11Texture2D,
                "WAIT_TIMEOUT": DXGI_ERROR_WAIT_TIMEOUT_U32,
                "hresult_u32": com_error_hresult_u32,
                "is_transient": is_transient_hresult,
                "TransientCtx": DXGITransientContext,
            }
            self._dxgi_event_ok = True
        except Exception:
            self._dxgi_api = None
            self._dxgi_event_ok = False

    def _dxgi_acquire_once(self, dup, timeout_ms: int) -> tuple[str, int]:
        api = self._dxgi_api
        if dup._frame_held:
            if not dup.release_frame():
                dup.updated = False
                return "recover", 0
        info = api["FRAME_INFO"]()
        res = ctypes.POINTER(api["IDXGIResource"])()
        try:
            dup.duplicator.AcquireNextFrame(
                max(0, int(timeout_ms)),
                ctypes.byref(info),
                ctypes.byref(res),
            )
        except api["COMError"] as ce:
            hresult = api["hresult_u32"](ce)
            if hresult == api["WAIT_TIMEOUT"]:
                dup.updated = False
                dup.accumulated_frames = 0
                return "timeout", 0
            if api["is_transient"](
                hresult,
                api["TransientCtx"].FRAME_INFO,
                api["TransientCtx"].SYSTEM_TRANSITION,
            ):
                dup.updated = False
                dup._frame_held = False
                return "recover", 0
            raise
        dup._frame_held = True
        try:
            dup.texture = res.QueryInterface(api["ID3D11Texture2D"])
        except api["COMError"]:
            dup.release_frame()
            dup.texture = ctypes.POINTER(api["ID3D11Texture2D"])()
            dup.updated = False
            return "timeout", 0
        present_ticks = int(info.LastPresentTime)
        dup.accumulated_frames = int(info.AccumulatedFrames)
        if present_ticks > 0:
            dup.latest_frame_ticks = present_ticks
        else:
            mouse_ticks = int(info.LastMouseUpdateTime)
            if mouse_ticks > 0:
                dup.latest_frame_ticks = mouse_ticks
        dup.updated = True
        return "ok", present_ticks

    def _grab_dxgi_blocking(self, timeout: float,
                            flush_stale_s: float = 0.0) -> tuple[Optional[np.ndarray], float]:
        cam = self._cam
        dup = getattr(cam, "_duplicator", None) if cam is not None else None
        if cam is None or dup is None or dup.duplicator is None:
            return None, 0.0
        deadline = time.perf_counter() + max(0.0, timeout)
        have_frame = False
        try:
            if flush_stale_s > 0.0 and timeout >= 0.002:
                status, present_ticks = self._dxgi_acquire_once(dup, 0)
                if status == "recover":
                    cam._recover_output()
                    return None, 0.0
                if status == "ok":
                    if present_ticks > 0 and dup.performance_frequency > 0:
                        age = time.perf_counter() - (present_ticks / dup.performance_frequency)
                        if flush_stale_s < age <= 5.0:
                            # Zero-copy discard of an aged desktop frame before event wait.
                            dup.release_frame()
                        else:
                            have_frame = True
                    else:
                        have_frame = True

            if not have_frame:
                rem_s = deadline - time.perf_counter()
                if rem_s <= 0.0:
                    return None, 0.0
                rem_ms = max(1, int(math.ceil(rem_s * 1000.0)))
                status, _ = self._dxgi_acquire_once(dup, rem_ms)
                if status == "timeout":
                    return None, 0.0
                if status == "recover":
                    cam._recover_output()
                    return None, 0.0

            try:
                with cam._multithread_guard():
                    fw, fh = cam._copy_region_to_stage(self._region)
                    frame = cam._process_staging_frame(frame_width=fw, frame_height=fh)
            finally:
                cam._release_frame_if_late_release()
            read_ts = time.perf_counter()
            return frame, self._resolve_sync_ts(read_ts)
        except Exception:
            self._dxgi_event_ok = False
            raise

    def _resolve_sync_ts(self, read_ts: float) -> float:
        dup = getattr(self._cam, "_duplicator", None)
        provider_ts = getattr(dup, "latest_frame_time", None) if dup is not None else None
        if provider_ts is not None:
            try:
                candidate_ts = float(provider_ts)
                source_age = read_ts - candidate_ts
                if (math.isfinite(candidate_ts) and candidate_ts > 0.0
                        and -0.001 <= source_age <= 5.0):
                    self.timestamp_mode = "provider"
                    return candidate_ts
            except (TypeError, ValueError, OverflowError):
                pass
        self.timestamp_mode = "user-read"
        return read_ts

    def _start_dxgi(self, name: str, region: tuple[int, int, int, int]) -> bool:
        cam = None
        try:
            cam = __import__(name).create(output_idx=self.cfg.monitor,
                                          output_color="BGR", max_buffer_len=2)
            cam.start(region=region, target_fps=self._capture_fps)
            self._cam = cam
            self._cam_name = name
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
        if self._sync_dxgi:
            return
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

    def grab_nowait(self) -> tuple[Optional[np.ndarray], float]:
        """Single non-blocking DXGI poll for zero-latency inter-frame triggerbot checks."""
        if not self._sync_dxgi or self._cam is None:
            return None, 0.0
        try:
            frame = self._cam.grab(region=self._region, copy=False, new_frame_only=True)
        except Exception:
            return None, 0.0
        if frame is None:
            return None, 0.0
        read_ts = time.perf_counter()
        return frame, self._resolve_sync_ts(read_ts)

    def grab(self, timeout: float = 0.002,
             flush_stale_s: float = 0.0) -> tuple[Optional[np.ndarray], float]:
        if self._mss is not None:
            raw = np.asarray(self._mss.grab(self._mss_box))
            # Timestamp immediately after the synchronous capture, before conversion.
            frame_ts = time.perf_counter()
            self.timestamp_mode = "mss-read"
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), frame_ts
        if self._sync_dxgi and self._cam is not None and self._dxgi_event_ok:
            try:
                return self._grab_dxgi_blocking(timeout=timeout, flush_stale_s=flush_stale_s)
            except Exception as e:
                if self._dxgi_event_ok:
                    print(f"[capture] DXGI grab failed: {e}")
                    self._fallback_to_mss()
                    return self.grab(timeout=timeout)
        if self._sync_dxgi and self._cam is not None:
            t_start = time.perf_counter()
            deadline = t_start + max(0.0, timeout)
            while True:
                try:
                    frame = self._cam.grab(region=self._region, copy=False, new_frame_only=True)
                except Exception as e:
                    print(f"[capture] DXGI grab failed: {e}")
                    self._fallback_to_mss()
                    return self.grab(timeout=timeout)
                if frame is not None:
                    read_ts = time.perf_counter()
                    return frame, self._resolve_sync_ts(read_ts)
                now_g = time.perf_counter()
                rem = deadline - now_g
                if rem <= 0.0:
                    return None, 0.0
                # Short yield during the first 1.2ms to catch an imminent phase-locked
                # present without Windows 1-2ms sleep overshoot; sleep if screen is idle.
                if now_g - t_start < 0.0012:
                    time.sleep(0)
                else:
                    time.sleep(min(0.001, rem))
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
                self._sync_dxgi = False
                self._dxgi_event_ok = False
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
            self._sync_dxgi = False
            self._dxgi_event_ok = False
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

class _OneEuro2D:
    """Camera-motion-compensated 2D One-Euro filter for aim-point de-jittering."""

    def __init__(self, min_cutoff: float = 4.5, beta: float = 0.015, d_cutoff: float = 2.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self._x: Optional[float] = None
        self._y: Optional[float] = None
        self._dx = 0.0
        self._dy = 0.0
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-3, cutoff))
        return 1.0 / (1.0 + tau / dt)

    def update(self, x: float, y: float, ts: float,
               landed_px: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
        if self._x is None or self._t is None:
            self._x, self._y, self._t = float(x), float(y), float(ts)
            self._dx = self._dy = 0.0
            return self._x, self._y
        dt = float(ts) - self._t
        if dt <= 1e-4 or dt > 0.12:
            self._x, self._y, self._t = float(x), float(y), float(ts)
            self._dx = self._dy = 0.0
            return self._x, self._y

        # Compensate for our own camera movement so snapping doesn't lag.
        px = self._x - landed_px[0]
        py = self._y - landed_px[1]

        rx = (x - px) / dt
        ry = (y - py) / dt
        ad = self._alpha(dt, self.d_cutoff)
        self._dx += ad * (rx - self._dx)
        self._dy += ad * (ry - self._dy)

        speed = math.hypot(self._dx, self._dy)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(dt, cutoff)
        self._x = px + a * (x - px)
        self._y = py + a * (y - py)
        self._t = float(ts)
        return self._x, self._y


class _MicroStepSender:
    """High-frequency (320Hz) micro-step SendInput pacer decoupled from 80Hz vision."""

    STEP_S = 1.0 / 320.0  # 3.125ms = 2x 160Hz game refresh

    def __init__(self, input_backend: Win32Input):
        self._input = input_backend
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._rem_t = 0.0
        self._res_x = 0.0
        self._res_y = 0.0
        self._sens = 1.0
        self._sent_log: list[tuple[float, float, float]] = []
        self._si_bad = 0
        self.failed = False
        self._thread = threading.Thread(
            target=self._run, name="aim-microstep", daemon=True
        )
        self._thread.start()

    @staticmethod
    def _quant(x: float) -> int:
        return math.floor(x + 0.5)

    def submit(self, gx: float, gy: float, span_s: float, sens: float) -> None:
        with self._lock:
            self._rem_x = float(gx)
            self._rem_y = float(gy)
            self._rem_t = max(self.STEP_S, min(0.030, float(span_s)))
            self._sens = float(sens)
            self._cond.notify()

    def cancel(self, clear_residual: bool = True) -> None:
        with self._lock:
            self._rem_x = 0.0
            self._rem_y = 0.0
            self._rem_t = 0.0
            if clear_residual:
                self._res_x = 0.0
                self._res_y = 0.0

    def take_sent(self) -> list[tuple[float, float, float]]:
        with self._lock:
            if not self._sent_log:
                return []
            out = self._sent_log
            self._sent_log = []
            return out

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def _run(self) -> None:
        step_s = self.STEP_S
        next_t: Optional[float] = None
        while not self._stop.is_set():
            with self._lock:
                while (not self._stop.is_set()
                       and not (self._rem_t > 1e-6 and (self._rem_x != 0.0 or self._rem_y != 0.0))):
                    next_t = None
                    self._cond.wait(timeout=0.1)
                if self._stop.is_set():
                    return

            now = time.perf_counter()
            if next_t is not None and now < next_t:
                wait = next_t - now
                if wait > 0.002:
                    time.sleep(wait - 0.0015)
                while time.perf_counter() < next_t:
                    if self._stop.is_set():
                        return
                    time.sleep(0)
                now = time.perf_counter()

            ix = iy = 0
            sens = 1.0
            with self._lock:
                if self._rem_t <= 1e-6 or (self._rem_x == 0.0 and self._rem_y == 0.0):
                    next_t = None
                    continue
                if self._rem_t <= step_s * 1.15:
                    mx, my = self._rem_x, self._rem_y
                    self._rem_x = self._rem_y = self._rem_t = 0.0
                else:
                    frac = step_s / self._rem_t
                    mx, my = self._rem_x * frac, self._rem_y * frac
                    self._rem_x -= mx
                    self._rem_y -= my
                    self._rem_t -= step_s
                rx = self._res_x + mx
                ry = self._res_y + my
                ix, iy = self._quant(rx), self._quant(ry)
                self._res_x, self._res_y = rx - ix, ry - iy
                sens = self._sens

            if ix or iy:
                sent = self._input.send_relative_move(ix, iy)
                if sent == 1:
                    send_ts = time.perf_counter()
                    with self._lock:
                        self._si_bad = 0
                        self._sent_log.append((send_ts, ix * sens, iy * sens))
                else:
                    with self._lock:
                        self._res_x += ix
                        self._res_y += iy
                        self._si_bad += 1
                        if self._si_bad == 5:
                            print(f"[aim] SendInput failing ({sent}) - aim disabled")
                            self.failed = True
                            self._rem_x = self._rem_y = self._rem_t = 0.0

            next_t = now + step_s


class _MmbTurboSender:
    """Dedicated MMB single-tapper: 20ms reliable tap, random 1.0s-2.5s period."""

    HOLD_S = 0.020          # 20ms down: 100% registered by 160Hz game, never treated as hold
    INTERVAL_MIN_S = 1.0    # minimum cycle (s)
    INTERVAL_MAX_S = 2.5    # maximum cycle (s)

    def __init__(self, input_backend: Win32Input):
        self._input = input_backend
        self._active = threading.Event()
        self._interrupt = threading.Event()
        self._stop = threading.Event()
        self._desired_active = False
        self._next_tap_at = 0.0
        self._thread = threading.Thread(
            target=self._run, name="mmb-turbo", daemon=True
        )
        self._thread.start()

    def set_active(self, active: bool) -> None:
        flag = bool(active)
        if flag == self._desired_active:
            return
        self._desired_active = flag
        if flag:
            self._interrupt.clear()
            self._active.set()
        else:
            self._active.clear()
            self._interrupt.set()

    def close(self) -> None:
        self._stop.set()
        self._active.set()
        self._interrupt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._active.wait()
            if self._stop.is_set():
                return
            if not self._active.is_set():
                continue
            now = time.perf_counter()
            rem = self._next_tap_at - now
            if rem > 0.0:
                self._interrupt.wait(timeout=rem)
                continue
            t0 = time.perf_counter()
            if not self._input.is_key_down(4):  # don't fight manual MMB hold
                if self._input.send_mmb(True) == 1:
                    try:
                        # Use _stop (not _interrupt) so a quick 20ms triggerbot tap
                        # never aborts the 20ms MMB press mid-click.
                        self._stop.wait(timeout=self.HOLD_S)
                    finally:
                        self._input.send_mmb(False)
            interval_s = random.uniform(self.INTERVAL_MIN_S, self.INTERVAL_MAX_S)
            self._next_tap_at = t0 + interval_s
            rem = self._next_tap_at - time.perf_counter()
            if rem > 0.0 and not self._stop.is_set() and self._active.is_set():
                self._interrupt.wait(timeout=rem)


class AimAssist:
    T_KILL = 0.100
    T_COAST = 0.045  # max short-horizon velocity coasting on 1-3 missed detection frames
    TB_MIN_HOLD_S = 0.020  # minimum LMB press duration so fast taps always register in-game
    TB_FAST_MAX_AGE = 0.022  # max YOLO box age (s) for inter-frame DXGI fast trigger
    TB_CLICK_LATENCY_S = 0.004  # SendInput click->game tick latency (not display photon latency)
    TB_Q_VK = 0x51  # VK for 'Q' (ultimate): pause triggerbot for 2s on press
    TB_Q_PAUSE_S = 2.0
    TB_ALT_VK = 0x12  # VK_MENU (Alt): built-in 1.0s triggerbot pause on press
    TB_ALT_PAUSE_S = 1.0
    TB_SHIFT_VK = 0x10  # VK_SHIFT: optional 1.0s triggerbot pause on press
    TB_SHIFT_PAUSE_S = 1.0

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
        self.rmb_on = bool(int(float(AIM_DEFAULTS["rmb_on"])))
        self._rmb_held = False
        self._rmb_held_since = 0.0
        self.mmb_on = bool(int(float(AIM_DEFAULTS["mmb_on"])))
        self.mmb_delay_s = 0.200
        self.lmb_on = bool(int(float(AIM_DEFAULTS["lmb_on"])))
        self.tb_sens = float(AIM_DEFAULTS["tb_sens"])
        self.tb_render_s = float(AIM_DEFAULTS["tb_render_ms"]) / 1000.0
        self.tb_cooldown_s = float(AIM_DEFAULTS["tb_cooldown_ms"]) / 1000.0
        self._tb_last_fire_ts = 0.0
        self.tb_assist_s = float(AIM_DEFAULTS["tb_assist_ms"]) / 1000.0
        self._tb_assist_until = 0.0
        self.shift_pause = bool(int(float(AIM_DEFAULTS["shift_pause"])))
        self._lmb_held = False
        self._lmb_held_since = 0.0
        self._tb_raw_moves: deque[tuple[float, int, int]] = deque(maxlen=256)
        self._tb_sent_moves: deque[tuple[float, float, float]] = deque(maxlen=128)
        self._tb_prev_ts: Optional[float] = None
        self._tb_tracks: list[tuple[float, float, float, float, int]] = []
        self._tb_last_frame_ts = 0.0
        self._tb_last_boxes: list[tuple[float, float, float, float, float, float, int]] = []
        self._tb_q_down = False
        self._tb_alt_down = False
        self._tb_shift_down = False
        self._tb_suppress_until = 0.0
        self._tb_pause_reason = ""
        self._debug_tb_zones: list = []
        self._debug_tb_cx: Optional[tuple[float, float]] = None
        self._debug_tb_hit = False
        self._debug_tb_gate_ok = True
        self.res_scale = 1.0
        self._tb_stat_yolo_mask = 0
        self._tb_stat_yolo_rect = 0
        self._tb_stat_fast_mask = 0
        self._tb_stat_age_sum = 0.0
        self._tb_stat_mdx_sum = 0.0
        self._tb_stat_lead_sum = 0.0
        self._tb_stat_edge_sum = 0.0
        self._tb_stat_edge_n = 0
        self._tb_stat_cap_hits = 0
        self._lmb_down_since: Optional[float] = None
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
        self._human_sent: list = []
        self._fly_x = self._fly_y = 0.0
        self._si_bad = 0
        self._hk2_motion = Hk2Motion()
        self._aim_filter = _OneEuro2D(min_cutoff=7.5, beta=0.030, d_cutoff=2.0)
        self.fg = None
        self._pacer = _MicroStepSender(self._input) if self.ok else None
        self._mmb_turbo = _MmbTurboSender(self._input) if self.ok else None
        self._raw_mouse = _RawMouseMonitor() if (self.ok and input_backend is None) else None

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
        a.rmb_on = bool(int(float(s.get("rmb_on", 0))))
        if not a.rmb_on:
            a.release_rmb()
        a.mmb_on = bool(int(float(s.get("mmb_on", 0))))
        if not a.mmb_on:
            a.release_mmb()
        a.lmb_on = bool(int(float(s.get("lmb_on", 0))))
        if not a.lmb_on:
            a.release_lmb()
        a.tb_sens = float(s.get("tb_sens", AIM_DEFAULTS["tb_sens"]))
        a.tb_render_s = max(0.0, float(s.get("tb_render_ms", AIM_DEFAULTS["tb_render_ms"]))) / 1000.0
        a.tb_cooldown_s = max(0.0, float(s.get("tb_cooldown_ms", AIM_DEFAULTS["tb_cooldown_ms"]))) / 1000.0
        a.tb_assist_s = max(0.0, float(s.get("tb_assist_ms", AIM_DEFAULTS["tb_assist_ms"]))) / 1000.0
        if a.tb_assist_s <= 0.0:
            a._tb_assist_until = 0.0
        a.shift_pause = bool(int(float(s.get("shift_pause", 0))))
        if not a.shift_pause:
            a._tb_shift_down = False
            if a._tb_pause_reason == "SHF":
                a._tb_suppress_until = 0.0
                a._tb_pause_reason = ""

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
        idx = a._active_profile if 0 <= a._active_profile < len(a._profiles) else 0
        a._active_profile = idx
        a.sens, a.gain, a.aim_h, a.fov = a._profiles[idx]

    def release_lmb(self) -> None:
        if self._lmb_held:
            self._input.send_lmb(False)
            self._lmb_held = False
            self._lmb_held_since = 0.0

    def release_rmb(self) -> None:
        if self._rmb_held:
            self._input.send_rmb(False)
            self._rmb_held = False
            self._rmb_held_since = 0.0

    def release_mmb(self) -> None:
        if self._mmb_turbo is not None:
            self._mmb_turbo.set_active(False)

    def release_tb(self) -> None:
        self.release_lmb()
        self.release_rmb()
        if self._lmb_down_since is None:
            self.release_mmb()

    def _poll_tb_q_pause(self, now: float) -> bool:
        """Pause triggerbot firing on Q (2s), Alt (1.0s), and optional Shift (1.0s) press."""
        if not self.ok or not self.enabled or not (self.lmb_on or self.rmb_on):
            self._tb_q_down = False
            self._tb_alt_down = False
            self._tb_shift_down = False
            return False

        def _check_edge(vk: int, prev: bool, dur_s: float, reason: str) -> bool:
            down = self._input.is_key_down(vk)
            if down and not prev:
                self._tb_suppress_until = max(self._tb_suppress_until, now + dur_s)
                self._tb_pause_reason = reason
                self._tb_assist_until = 0.0
                self.release_tb()
                self._tb_last_boxes.clear()
            return down

        self._tb_q_down = _check_edge(self.TB_Q_VK, self._tb_q_down, self.TB_Q_PAUSE_S, "Q")
        self._tb_alt_down = _check_edge(self.TB_ALT_VK, self._tb_alt_down, self.TB_ALT_PAUSE_S, "ALT")
        if self.shift_pause:
            self._tb_shift_down = _check_edge(
                self.TB_SHIFT_VK, self._tb_shift_down, self.TB_SHIFT_PAUSE_S, "SHF"
            )
        else:
            self._tb_shift_down = False

        if now < self._tb_suppress_until:
            self._tb_assist_until = 0.0
            self.release_tb()
            return True
        return False

    def update_rmb_hold(self) -> None:
        self._poll_tb_q_pause(time.perf_counter())
        gate_ok = (self.fg is None or self.fg.allow())
        if not self.ok or not self.enabled or self.observe_only or not gate_ok:
            self._lmb_down_since = None
            self._tb_assist_until = 0.0
            self.release_tb()
            self.release_mmb()
            return

        if not self.lmb_on:
            self.release_lmb()
        if not self.rmb_on:
            self.release_rmb()

        if self._lmb_held or self._rmb_held:
            self._lmb_down_since = None
            if self.tb_cooldown_s > 0.0:
                self._maybe_release_tb(time.perf_counter())
            if self._mmb_turbo is not None:
                self._mmb_turbo.set_active(self.mmb_on)
            return

        if not self.mmb_on or not self._input.is_key_down(1):  # VK_LBUTTON
            self._lmb_down_since = None
            self.release_mmb()
            return

        now = time.perf_counter()
        if self._lmb_down_since is None:
            self._lmb_down_since = now
        held_s = now - self._lmb_down_since
        if self._mmb_turbo is not None:
            self._mmb_turbo.set_active(held_s >= self.mmb_delay_s)

    def has_binding(self) -> bool:
        return any(self.hotkeys)

    def hotkey_down(self) -> bool:
        if not self.ok:
            return False
        for vk in self.hotkeys:
            if not vk:
                continue
            if vk == 1 and self._lmb_held:
                continue
            if vk == 2 and self._rmb_held:
                continue
            if self._input.is_key_down(vk):
                return True
        return False

    def needs_inference(self) -> bool:
        if not self.ok or not self.enabled:
            return False
        if self.hotkey_down():
            return True
        if self.lmb_on or self.rmb_on:
            return self.observe_only or self.fg is None or self.fg.allow()
        return False

    def _drain_raw_mouse(self, to_human: bool = True) -> None:
        if self._raw_mouse is None or not self._raw_mouse.ok:
            return
        moves = self._raw_mouse.take_moves()
        if not moves:
            return
        if to_human:
            sens = self.sens
            for move_ts, dx, dy in moves:
                self._human_sent.append([move_ts, dx * sens, dy * sens])
        if self.lmb_on or self.rmb_on:
            self._tb_raw_moves.extend(moves)

    def _tb_camera_shift(self, t_start: float, t_end: float, sens: float) -> tuple[float, float, float]:
        """Return (cam_dx_px, cam_dy_px, raw_mouse_counts) that landed between t_start and t_end."""
        dx = dy = 0.0
        raw_dx = raw_dy = 0.0
        t_render = self.tb_render_s if self.tb_render_s > 0.0 else self.t_act
        for move_ts, rdx, rdy in self._tb_raw_moves:
            land_ts = move_ts + t_render
            if t_start < land_ts <= t_end:
                dx += rdx * sens
                dy += rdy * sens
                raw_dx += rdx
                raw_dy += rdy
        for land_ts, px_x, px_y in self._tb_sent_moves:
            if t_start < land_ts <= t_end:
                dx += px_x
                dy += px_y
        return dx, dy, math.hypot(raw_dx, raw_dy)

    @staticmethod
    def _tb_core_rects(x1: float, y1: float, x2: float, y2: float,
                       holding: bool = False,
                       bottom_cropped: bool = False,
                       top_cropped: bool = False) -> tuple[tuple[float, float, float, float],
                                                           tuple[float, float, float, float]]:
        """Adaptive geometric fallback when red-outline silhouette mask is unavailable."""
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        bx = (x1 + x2) * 0.5
        ar = bw / bh
        pad = 0.04 if holding else 0.0
        # Widen core for tank/mech silhouettes (e.g. D.Va); tighten bottom to avoid leg gaps.
        wide_scale = min(1.0, max(0.0, (ar - 0.55) / 0.35))
        head_frac = 0.18 + 0.12 * wide_scale + pad
        torso_frac = 0.24 + 0.14 * wide_scale + pad
        head_hw = max(2.0, head_frac * bw)
        torso_hw = max(2.5, torso_frac * bw)
        if top_cropped and not bottom_cropped:
            head_rect = (bx - head_hw, y1 + 0.02 * bh, bx + head_hw, y1 + 0.16 * bh)
            torso_rect = (bx - torso_hw, y1 + 0.04 * bh, bx + torso_hw, y1 + 0.72 * bh)
            return head_rect, torso_rect
        torso_bot = 0.88 if bottom_cropped else 0.58
        head_bot = 0.34 if bottom_cropped else 0.24
        head_rect = (bx - head_hw, y1 + 0.04 * bh, bx + head_hw, y1 + head_bot * bh)
        torso_rect = (bx - torso_hw, y1 + (head_bot - 0.04) * bh, bx + torso_hw, y1 + torso_bot * bh)
        return head_rect, torso_rect

    @classmethod
    def _tb_point_in_core(cls, cx: float, cy: float,
                          x1: float, y1: float, x2: float, y2: float,
                          holding: bool = False, bottom_cropped: bool = False,
                          top_cropped: bool = False) -> bool:
        head_rect, torso_rect = cls._tb_core_rects(
            x1, y1, x2, y2, holding=holding, bottom_cropped=bottom_cropped, top_cropped=top_cropped
        )
        if head_rect[0] <= cx <= head_rect[2] and head_rect[1] <= cy <= head_rect[3]:
            return True
        if torso_rect[0] <= cx <= torso_rect[2] and torso_rect[1] <= cy <= torso_rect[3]:
            return True
        return False

    def _fire_tb(self, now: float) -> bool:
        if self.tb_cooldown_s > 0.0 and (now - self._tb_last_fire_ts) < self.tb_cooldown_s:
            return False
        fired = False
        if self.lmb_on and not self._lmb_held and not self._input.is_key_down(1):
            if self._input.send_lmb(True) == 1:
                self._lmb_held = True
                self._lmb_held_since = now
                fired = True
        if self.rmb_on and not self._rmb_held and not self._input.is_key_down(2):
            if self._input.send_rmb(True) == 1:
                self._rmb_held = True
                self._rmb_held_since = now
                fired = True
        if fired:
            self._tb_last_fire_ts = now
            if self.tb_assist_s > 0.0:
                self._tb_assist_until = max(self._tb_assist_until, now + self.tb_assist_s)
        if self.mmb_on and self._mmb_turbo is not None and (self._lmb_held or self._rmb_held):
            self._mmb_turbo.set_active(True)
        return fired

    def _record_tb_shot(self, source: str, age_ms: float, mdx_px: float,
                        lead_px: float, edge_px: Optional[float], capped: bool) -> None:
        if source == "yolo_mask":
            self._tb_stat_yolo_mask += 1
        elif source == "fast_mask":
            self._tb_stat_fast_mask += 1
        else:
            self._tb_stat_yolo_rect += 1
        self._tb_stat_age_sum += max(0.0, float(age_ms))
        self._tb_stat_mdx_sum += max(0.0, float(mdx_px))
        self._tb_stat_lead_sum += max(0.0, float(lead_px))
        if edge_px is not None:
            self._tb_stat_edge_sum += max(0.0, float(edge_px))
            self._tb_stat_edge_n += 1
        if capped:
            self._tb_stat_cap_hits += 1

    def tb_stats_take(self) -> dict:
        n = self._tb_stat_yolo_mask + self._tb_stat_fast_mask + self._tb_stat_yolo_rect
        edge_n = self._tb_stat_edge_n
        out = {
            "n": n,
            "yolo_mask": self._tb_stat_yolo_mask,
            "fast_mask": self._tb_stat_fast_mask,
            "yolo_rect": self._tb_stat_yolo_rect,
            "age": (self._tb_stat_age_sum / n) if n else 0.0,
            "mdx": (self._tb_stat_mdx_sum / n) if n else 0.0,
            "lead": (self._tb_stat_lead_sum / n) if n else 0.0,
            "edge": (self._tb_stat_edge_sum / edge_n) if edge_n else 0.0,
            "edge_n": edge_n,
            "cap": self._tb_stat_cap_hits,
        }
        self._tb_stat_yolo_mask = 0
        self._tb_stat_yolo_rect = 0
        self._tb_stat_fast_mask = 0
        self._tb_stat_age_sum = 0.0
        self._tb_stat_mdx_sum = 0.0
        self._tb_stat_lead_sum = 0.0
        self._tb_stat_edge_sum = 0.0
        self._tb_stat_edge_n = 0
        self._tb_stat_cap_hits = 0
        return out

    @staticmethod
    def _tb_edge_distance(mask, mx: int, my: int, max_d: int = 24) -> float:
        mh, mw = mask.shape
        if not (0 <= mx < mw and 0 <= my < mh and mask[my, mx] > 0):
            return 0.0
        best = max_d
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            dist = 0
            for step in range(1, max_d + 1):
                nx = mx + dx * step
                ny = my + dy * step
                if not (0 <= nx < mw and 0 <= ny < mh and mask[ny, nx] > 0):
                    break
                dist = step
            if dist < best:
                best = dist
        return float(best)

    def _maybe_release_tb(self, now: float) -> None:
        if self._lmb_held and (now - self._lmb_held_since) >= self.TB_MIN_HOLD_S:
            self.release_lmb()
        if self._rmb_held and (now - self._rmb_held_since) >= self.TB_MIN_HOLD_S:
            self.release_rmb()
        if not (self._lmb_held or self._rmb_held) and self._lmb_down_since is None:
            self.release_mmb()

    @staticmethod
    def _tb_contours_from_mask(mask, ox: int, oy: int):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shifted = []
        for c in cnts:
            c2 = c.copy()
            c2[:, 0, 0] += ox
            c2[:, 0, 1] += oy
            shifted.append(c2)
        return shifted

    @staticmethod
    def _tb_eval_target(frame_bgr, box, cx: float, cy: float, lx: float, ly: float,
                        fh: int, holding: bool, fast_only: bool = False,
                        allow_fallback: bool = True, clip_to_box: bool = True,
                        res_scale: float = 1.0,
                        clip_margin: Optional[tuple[int, int, int]] = None):
        """Test (cx, cy) against real red-outline silhouette (shifted by lx, ly), or fallback rects.

        Defers cv2.findContours so callers can fire SendInput(LEFTDOWN) BEFORE any preview drawing work.
        Returns (hit, zone_tuple, source, edge_px).
        """
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        raw_c = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        pred_c = (raw_c[0] + lx, raw_c[1] + ly)

        qpt = (round(cx - lx), round(cy - ly)) if fast_only else None
        sil = (build_enemy_silhouette(frame_bgr, box, query_pt=qpt, holding=holding,
                                      clip_to_box=clip_to_box, res_scale=res_scale,
                                      clip_margin=clip_margin,
                                      allow_core_fusion=allow_fallback)
               if frame_bgr is not None else None)
        if sil is not None:
            rx1, ry1, rx2, ry2, mask = sil
            if mask is None:
                return False, ("mask", None, raw_c, pred_c, False), "mask", None
            mx = round(cx - lx) - rx1
            my = round(cy - ly) - ry1
            core_r = _tb_core_radius(bw, bh, res_scale)
            hit = _tb_mask_hit(mask, mx, my, holding, core_r)
            edge_ctx = (mask, mx, my) if hit else None
            return hit, ("mask_raw", (mask, rx1 + round(lx), ry1 + round(ly)), raw_c, pred_c, hit), "mask", edge_ctx

        if not allow_fallback:
            return False, None, "mask", None

        edge_thr = 4.0 * max(1.0, float(res_scale))
        bottom_cropped = (fh > 0 and y2 >= fh - edge_thr)
        top_cropped = (fh > 0 and y1 <= edge_thr)
        hr, tr = AimAssist._tb_core_rects(
            x1 + lx, y1 + ly, x2 + lx, y2 + ly,
            holding=holding, bottom_cropped=bottom_cropped, top_cropped=top_cropped,
        )
        hit_h = hr[0] <= cx <= hr[2] and hr[1] <= cy <= hr[3]
        hit_t = tr[0] <= cx <= tr[2] and tr[1] <= cy <= tr[3]
        hit = hit_h or hit_t
        return hit, ("rect", (hr, tr, hit_h, hit_t), raw_c, pred_c, hit), "rect", None

    def _tb_finalize_zones(self, raw_zones: list) -> list:
        out = []
        for item in raw_zones:
            if item is None:
                continue
            kind, geom, raw_c, pred_c, hit_any = item
            if kind == "mask_raw":
                mask, ox, oy = geom
                out.append(("mask", self._tb_contours_from_mask(mask, ox, oy), raw_c, pred_c, hit_any))
            else:
                out.append(item)
        return out

    def _tb_reset(self) -> None:
        self._tb_prev_ts = None
        self._tb_tracks.clear()
        self._tb_last_frame_ts = 0.0
        self._tb_last_boxes.clear()
        self._debug_tb_zones = []
        self._debug_tb_cx = None
        self._debug_tb_hit = False

    def can_fast_trigger(self, now: float) -> bool:
        """True when inter-frame DXGI polling can evaluate fresh frames around a nearby YOLO enemy."""
        if (not self.ok or not self.enabled or self.observe_only
                or not (self.lmb_on or self.rmb_on) or not self._tb_last_boxes):
            return False
        if (self.tb_cooldown_s > 0.0 and not (self._lmb_held or self._rmb_held)
                and (now - self._tb_last_fire_ts) < self.tb_cooldown_s):
            return False
        if self._poll_tb_q_pause(now):
            return False
        if (now - self._tb_last_frame_ts) > self.TB_FAST_MAX_AGE:
            return False
        return self.fg is None or self.fg.allow()

    def fast_trigger(self, frame, frame_ts: float, _checked: bool = False) -> bool:
        """Zero-YOLO inter-frame trigger check on a brand-new DXGI frame (~0.3ms CPU)."""
        if not _checked and not self.can_fast_trigger(time.perf_counter()):
            return False
        now = time.perf_counter()
        if (not math.isfinite(float(frame_ts)) or frame_ts <= 0.0 or frame_ts > now):
            fts = now
        else:
            fts = float(frame_ts)
        if fts <= self._tb_last_frame_ts:
            return False

        self._drain_raw_mouse(to_human=False)
        if self.armed:
            self._retire_sent(fts)

        h, w = frame.shape[:2]
        s = max(1.0, float(getattr(self, "res_scale", 1.0)))
        sens = self.tb_sens
        cdx, cdy, _ = self._tb_camera_shift(self._tb_last_frame_ts, fts, sens)
        c_len = math.hypot(cdx, cdy)
        c_cap = 40.0 * s
        c_capped = c_len > c_cap
        if c_capped:
            cdx, cdy = cdx * c_cap / c_len, cdy * c_cap / c_len

        mdx = mdy = 0.0
        raw_since = fts - self.tb_render_s
        for move_ts, rdx, rdy in self._tb_raw_moves:
            if move_ts >= raw_since:
                mdx += rdx * sens
                mdy += rdy * sens
        m_len = math.hypot(mdx, mdy)
        m_cap = 8.0 * s
        m_capped = m_len > m_cap
        if m_capped:
            mdx, mdy = mdx * m_cap / m_len, mdy * m_cap / m_len
        fly_scale = (self.tb_sens / self.sens) if (self.armed and self.sens > 1e-3) else 0.0
        cx = w * 0.5 + mdx + self._fly_x * fly_scale
        cy = h * 0.5 + mdy + self._fly_y * fly_scale

        dt_yolo = max(0.0, fts - self._tb_last_frame_ts)
        fast_horizon = min(0.026, max(0.0, now - fts) + self.tb_render_s + self.TB_CLICK_LATENCY_S)
        l_cap = 10.0 * s
        tb_holding = self._lmb_held or self._rmb_held
        for x1, y1, x2, y2, vx, vy, hits in self._tb_last_boxes:
            bx_dx = (vx * dt_yolo) if hits >= 2 else 0.0
            bx_dy = (vy * dt_yolo) if hits >= 2 else 0.0
            sx1, sy1 = x1 - cdx + bx_dx, y1 - cdy + bx_dy
            sx2, sy2 = x2 - cdx + bx_dx, y2 - cdy + bx_dy
            lx = ly = 0.0
            l_capped = False
            if hits >= 2:
                lx, ly = vx * fast_horizon, vy * fast_horizon
                l_len = math.hypot(lx, ly)
                if l_len > l_cap:
                    lx, ly = lx * l_cap / l_len, ly * l_cap / l_len
                    l_capped = True
            pad_x = max(10.0 * s, 0.18 * (sx2 - sx1))
            pad_y = max(6.0 * s, 0.08 * (sy2 - sy1))
            if not ((sx1 + lx - pad_x) <= cx <= (sx2 + lx + pad_x)
                    and (sy1 + ly - pad_y) <= cy <= (sy2 + ly + pad_y)):
                continue
            clip_margin = (
                max(6, int(round(min(22.0 * s, 0.12 * (sx2 - sx1))))),
                max(2, int(round(3.0 * s))),
                max(4, int(round(min(10.0 * s, 0.05 * (sy2 - sy1))))),
            )
            hit_i, _, _, edge_ctx = self._tb_eval_target(
                frame, (sx1, sy1, sx2, sy2), cx, cy, lx, ly, h,
                holding=tb_holding, fast_only=True, allow_fallback=False,
                clip_to_box=False, res_scale=s, clip_margin=clip_margin,
            )
            if hit_i:
                if self._fire_tb(now):
                    edge_px = (
                        self._tb_edge_distance(*edge_ctx)
                        if (edge_ctx is not None and self.log_s > 0)
                        else None
                    )
                    self._record_tb_shot(
                        "fast_mask", max(0.0, (now - fts) * 1e3),
                        math.hypot(mdx, mdy), math.hypot(lx, ly), edge_px,
                        c_capped or m_capped or l_capped,
                    )
                if self.tb_cooldown_s > 0.0:
                    self._maybe_release_tb(now)
                self._debug_tb_hit = True
                return True

        self._maybe_release_tb(now)
        return False

    def update_trigger(self, boxes, scores, w: int, h: int, conf_min: float = 0.0,
                       frame_ts: Optional[float] = None, frame=None,
                       want_debug: bool = False) -> bool:
        """Auto-press LMB/RMB immediately when real-time crosshair aligns with an enemy's silhouette."""
        self._debug_tb_zones = []
        self._debug_tb_cx = None
        self._debug_tb_hit = False
        gate_ok = (self.fg is None or self.fg.allow())
        self._debug_tb_gate_ok = gate_ok

        if not self.ok or not self.enabled or not (self.lmb_on or self.rmb_on):
            self._tb_reset()
            self.release_tb()
            return False

        now = time.perf_counter()
        q_paused = self._poll_tb_q_pause(now)

        s = max(1.0, float(getattr(self, "res_scale", 1.0)))

        # When gate blocks, observe-only is active, or Q-pause is active, never inject LMB/RMB,
        # but still expose silhouette contours when Preview is open so user can inspect hitboxes.
        if self.observe_only or not gate_ok or q_paused:
            self._tb_prev_ts = None
            self._tb_tracks.clear()
            self._tb_last_frame_ts = 0.0
            self._tb_last_boxes.clear()
            self.release_tb()
            if want_debug and boxes is not None and len(boxes) > 0:
                if conf_min > 0.0 and scores is not None and len(scores) == len(boxes):
                    boxes = boxes[scores >= conf_min]
                cx0, cy0 = w * 0.5, h * 0.5
                self._debug_tb_cx = (cx0, cy0)
                raw_zones = []
                for b in boxes:
                    hit_i, z, _, _ = self._tb_eval_target(
                        frame, b, cx0, cy0, 0.0, 0.0, h, holding=False, fast_only=False, res_scale=s
                    )
                    raw_zones.append(z)
                    if hit_i:
                        self._debug_tb_hit = True
                self._debug_tb_zones = self._tb_finalize_zones(raw_zones)
            return False

        if (frame_ts is None or not math.isfinite(float(frame_ts))
                or frame_ts <= 0.0 or frame_ts > now):
            fts = now
        else:
            fts = float(frame_ts)

        self._drain_raw_mouse(to_human=False)
        if self.armed:
            self._retire_sent(fts)
        cutoff = now - 0.25
        while self._tb_raw_moves and self._tb_raw_moves[0][0] < cutoff:
            self._tb_raw_moves.popleft()
        while self._tb_sent_moves and self._tb_sent_moves[0][0] < cutoff:
            self._tb_sent_moves.popleft()

        if boxes is None or len(boxes) == 0:
            self._tb_reset()
            self._maybe_release_tb(now)
            return False

        tb_holding = self._lmb_held or self._rmb_held
        if conf_min > 0.0 and scores is not None and len(scores) == len(boxes):
            thr = max(0.05, conf_min - 0.05) if tb_holding else conf_min
            boxes = boxes[scores >= thr]
            if len(boxes) == 0:
                self._tb_reset()
                self._maybe_release_tb(now)
                return False

        sens = self.tb_sens
        obs_dt = (fts - self._tb_prev_ts) if self._tb_prev_ts is not None else 0.0
        valid_dt = 0.002 <= obs_dt <= 0.080
        cam_dx, cam_dy, raw_mag = (
            self._tb_camera_shift(self._tb_prev_ts, fts, sens)
            if (valid_dt and self._tb_prev_ts is not None) else (0.0, 0.0, 0.0)
        )
        recent_rx = recent_ry = 0.0
        recent_cut = now - 0.045
        for move_ts, rdx, rdy in self._tb_raw_moves:
            if move_ts >= recent_cut:
                recent_rx += rdx
                recent_ry += rdy
        mouse_panning = (raw_mag >= 12.0) or (math.hypot(recent_rx, recent_ry) >= 18.0)

        used_prev: set[int] = set()
        new_tracks: list[tuple[float, float, float, float, int]] = []
        box_vels: list[tuple[float, float, int]] = []
        near_boxes: list[tuple[float, float, float, float]] = []
        cx0, cy0 = w * 0.5, h * 0.5
        near_rad = 110.0 * s
        max_spd = 2500.0 * s
        for b in boxes:
            x1, y1, x2, y2 = map(float, b)
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            bx, by = (x1 + x2) * 0.5, (y1 + y2) * 0.5

            vx = vy = 0.0
            hits = 0
            if valid_dt and not mouse_panning and self._tb_tracks:
                gate = max(24.0 * s, 0.50 * max(bw, bh))
                best_j = -1
                best_d = gate
                for j, (pbx, pby, pvx, pvy, phits) in enumerate(self._tb_tracks):
                    if j in used_prev:
                        continue
                    d = math.hypot(bx - (pbx - cam_dx), by - (pby - cam_dy))
                    if d < best_d:
                        best_d = d
                        best_j = j
                if best_j >= 0:
                    used_prev.add(best_j)
                    pbx, pby, pvx, pvy, phits = self._tb_tracks[best_j]
                    ox = (bx - (pbx - cam_dx)) / obs_dt
                    oy = (by - (pby - cam_dy)) / obs_dt
                    spd = math.hypot(ox, oy)
                    if spd > max_spd:
                        ox, oy = ox * max_spd / spd, oy * max_spd / spd
                    if phits >= 1:
                        vx = pvx + 0.45 * (ox - pvx)
                        vy = pvy + 0.45 * (oy - pvy)
                    else:
                        vx, vy = ox, oy
                    hits = phits + 1
            # Cache YOLO-verified boxes near screen center (with velocity) for inter-frame DXGI fast polling.
            nx = min(max(cx0, x1), x2)
            ny = min(max(cy0, y1), y2)
            if math.hypot(cx0 - nx, cy0 - ny) <= near_rad:
                near_boxes.append((x1, y1, x2, y2, vx, vy, hits))
            new_tracks.append((bx, by, vx, vy, hits))
            box_vels.append((vx, vy, hits))
        self._tb_prev_ts = fts
        self._tb_tracks = new_tracks
        self._tb_last_frame_ts = fts
        self._tb_last_boxes = near_boxes

        mdx = mdy = 0.0
        raw_since = fts - self.tb_render_s
        for move_ts, rdx, rdy in self._tb_raw_moves:
            if move_ts >= raw_since:
                mdx += rdx * sens
                mdy += rdy * sens
        m_len = math.hypot(mdx, mdy)
        m_cap = 10.0 * s
        m_capped = m_len > m_cap
        if m_capped:
            mdx, mdy = mdx * m_cap / m_len, mdy * m_cap / m_len
        fly_scale = (self.tb_sens / self.sens) if (self.armed and self.sens > 1e-3) else 0.0
        cx = cx0 + mdx + self._fly_x * fly_scale
        cy = cy0 + mdy + self._fly_y * fly_scale
        self._debug_tb_cx = (cx, cy)

        horizon = min(0.028, max(0.0, now - fts) + self.tb_render_s + self.TB_CLICK_LATENCY_S)
        l_cap = 10.0 * s
        aabb_pad = 2.0 * s
        cands_hot = []
        cands_far = []
        for b, (vx, vy, hits) in zip(boxes, box_vels):
            x1, y1, x2, y2 = map(float, b)
            lx = ly = 0.0
            l_capped = False
            if hits >= 2:
                lx, ly = vx * horizon, vy * horizon
                l_len = math.hypot(lx, ly)
                if l_len > l_cap:
                    lx, ly = lx * l_cap / l_len, ly * l_cap / l_len
                    l_capped = True
            in_aabb = ((x1 + lx - aabb_pad) <= cx <= (x2 + lx + aabb_pad)
                       and (y1 + ly - aabb_pad) <= cy <= (y2 + ly + aabb_pad))
            if in_aabb:
                cands_hot.append((b, lx, ly, l_capped))
            elif want_debug:
                cands_far.append((b, lx, ly))

        # Critical path: evaluate crosshair-overlapping candidates FIRST and fire
        # SendInput IMMEDIATELY on first hit — BEFORE findContours or other boxes!
        hit = False
        raw_zones = []
        for b, lx, ly, l_capped in cands_hot:
            hit_i, z, src, edge_ctx = self._tb_eval_target(
                frame, b, cx, cy, lx, ly, h,
                holding=tb_holding, fast_only=(not want_debug), res_scale=s,
            )
            if hit_i and not hit:
                hit = True
                if self._fire_tb(now):
                    edge_px = (
                        self._tb_edge_distance(*edge_ctx)
                        if (edge_ctx is not None and self.log_s > 0)
                        else None
                    )
                    self._record_tb_shot(
                        "yolo_mask" if src == "mask" else "yolo_rect",
                        max(0.0, (now - fts) * 1e3),
                        math.hypot(mdx, mdy),
                        math.hypot(lx, ly),
                        edge_px,
                        m_capped or l_capped,
                    )
            if want_debug:
                raw_zones.append(z)
            elif hit:
                break

        if not hit or self.tb_cooldown_s > 0.0:
            self._maybe_release_tb(now)

        # Deferred preview visualization (runs strictly AFTER trigger output has been sent).
        if want_debug:
            for b, lx, ly in cands_far:
                _, z, _, _ = self._tb_eval_target(
                    frame, b, cx, cy, lx, ly, h,
                    holding=tb_holding, fast_only=False, res_scale=s,
                )
                raw_zones.append(z)
            self._debug_tb_zones = self._tb_finalize_zones(raw_zones)
        self._debug_tb_hit = hit
        return hit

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

    def close(self) -> None:
        self.release_tb()
        self.release_mmb()
        if self._raw_mouse is not None:
            self._raw_mouse.close()
            self._raw_mouse = None
        if self._mmb_turbo is not None:
            self._mmb_turbo.close()
            self._mmb_turbo = None
        if self._pacer is not None:
            self._pacer.close()
            self._pacer = None

    @property
    def raw_mouse_ok(self) -> bool:
        return bool(self._raw_mouse is not None and self._raw_mouse.ok)

    def _sync_sent(self) -> None:
        if self._pacer is not None:
            if self._pacer.failed:
                self.ok = False
            for send_ts, px_x, px_y in self._pacer.take_sent():
                self._sent.append([send_ts, px_x, px_y])
                self._fly_x += px_x
                self._fly_y += px_y
                if self.lmb_on or self.rmb_on:
                    fly_scale = (self.tb_sens / self.sens) if self.sens > 1e-3 else 1.0
                    self._tb_sent_moves.append(
                        (send_ts + self.tb_render_s, px_x * fly_scale, px_y * fly_scale)
                    )
        self._drain_raw_mouse(to_human=True)

    def _retire_sent(self, frame_ts: float) -> None:
        self._sync_sent()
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

        # Retire physical human mouse moves into _landed_since_obs (never _fly_x/_fly_y)
        # so velocity estimation, lock prediction, and One-Euro filter compensate for
        # manual hand aiming without fighting intentional flicks.
        if self._human_sent:
            h_pending = []
            for move_ts, px_x, px_y in self._human_sent:
                age = frame_ts - move_ts
                if age >= self.t_act:
                    if age <= 0.300:
                        self._landed_since_obs[0] += px_x
                        self._landed_since_obs[1] += px_y
                else:
                    h_pending.append([move_ts, px_x, px_y])
            self._human_sent = h_pending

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
        self._human_sent = []
        self._fly_x = self._fly_y = 0.0
        self._aim_filter.reset()
        self._drain_raw_mouse(to_human=False)
        if self._pacer is not None:
            self._pacer.cancel(clear_residual=True)
            self._pacer.take_sent()

    # Keep backwards-compatible alias.
    _reset_motion = reset_motion

    def _soft_switch(self) -> None:
        self._hk2_motion.reset()
        self._aim_filter.reset()
        self._res = (0.0, 0.0)
        self._idle_cmds = 0
        self._assoc_match = False
        if self._pacer is not None:
            self._pacer.cancel(clear_residual=True)

    def _lost(self, now: float, dt: float = 0.016) -> None:
        if self._lock is not None and now - self._t_seen >= max(3.0 * dt, self.T_KILL):
            self._tb_assist_until = 0.0
            self.reset_motion(now)

    def _on_miss(self, now: float, dt: float) -> None:
        """Coast smoothly at decayed velocity over 1-3 missed frames (<= T_COAST)."""
        if (self._lock is not None and not self.observe_only
                and self._hk2_motion.sample_count >= 3):
            miss_age = now - self._t_seen
            if 0.0 < miss_age <= self.T_COAST:
                vx, vy = self._hk2_motion.velocity
                if math.hypot(vx, vy) >= 25.0:
                    decay = 0.72 * max(0.0, 1.0 - miss_age / self.T_COAST)
                    sx = vx * dt * decay
                    sy = vy * dt * decay
                    cap = min(60.0, 40.0 * self.sens,
                              self.max_speed * dt if self.max_speed > 0 else 1e9)
                    length = math.hypot(sx, sy)
                    if length > cap and length > 1e-9:
                        sx, sy = sx * cap / length, sy * cap / length
                    gx, gy = sx / self.sens, sy / self.sens
                    if (gx or gy) and self._pacer is not None:
                        self._pacer.submit(gx, gy, dt, self.sens)
                    return
        if self._pacer is not None:
            self._pacer.cancel(clear_residual=False)
        self._lost(now, dt)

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
            if (vk and not (vk == 1 and self._lmb_held)
                    and not (vk == 2 and self._rmb_held)
                    and self._input.is_key_down(vk)):
                rank = (_vk_priority(vk), i)
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    active_profile = i
        if (active_profile is None and self.tb_assist_s > 0.0
                and step_ts < self._tb_assist_until
                and (self.lmb_on or self.rmb_on)
                and not self._poll_tb_q_pause(step_ts)):
            active_profile = 0
        if active_profile is None:
            self.reset_motion()
            return
        if active_profile != self._active_profile:
            # Profile changes can alter aim_h/sensitivity, but not target identity.
            # Track velocity is based on the box center, so reset only output
            # smoothing and residuals rather than the target motion fit.
            self._hk2_motion.reset_output()
            self._aim_filter.reset()
            self._res = (0.0, 0.0)
            self._idle_cmds = 0
            if self._pacer is not None:
                self._pacer.cancel(clear_residual=True)
        self._active_profile = active_profile
        self.sens, self.gain, self.aim_h, self.fov = self._profiles[active_profile]
        self.armed = True
        # Safety gate: never inject outside the target window.
        if not self.observe_only and self.fg is not None and not self.fg.allow():
            self.armed = False
            self._tb_assist_until = 0.0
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
            self._on_miss(step_ts, dt)
            return
        if conf_min > 0.0 and scores is not None and len(scores) == len(boxes):
            thr = conf_min if self._lock is None else max(0.05, conf_min - 0.1)
            boxes = boxes[scores >= thr]
            if len(boxes) == 0:
                self._on_miss(step_ts, dt)
                return
        self.n_tgt = len(boxes)

        pred_ctr, obs_dt = self._predict_lock_center(frame_ts)
        c = self._pick(boxes, cx, cy, pred_ctr=pred_ctr, obs_dt=obs_dt)
        if c is None:
            self._on_miss(step_ts, dt)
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

        # De-jitter aim point with camera-compensated One-Euro filter; keep
        # box center raw for velocity/association.
        c_smooth = self._aim_filter.update(c[0], c[1], frame_ts, landed_px)
        gx, gy = self._hk2_motion.move(
            c_smooth, self._ctr, (cx, cy), landed_px,
            (self._fly_x, self._fly_y),
            step_ts, frame_ts, dt, self.t_obs + self.t_act,
            self.sens, self.gain, self.tau, self.max_speed,
            adaptive=True)
        self._cmd_sum += math.hypot(gx, gy)
        self._cmd_n += 1
        if self.observe_only:
            # Dry-run still updates association and motion estimates, but never injects.
            return
        if not (gx or gy):
            self._idle_cmds += 1
            if self._idle_cmds >= 8:
                self._res = (0.0, 0.0)
                if self._pacer is not None:
                    self._pacer.cancel(clear_residual=True)
            elif self._pacer is not None:
                self._pacer.cancel(clear_residual=False)
            return
        self._idle_cmds = 0
        if self._pacer is not None:
            self._pacer.submit(gx, gy, dt, self.sens)
            return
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
                if self.lmb_on or self.rmb_on:
                    fly_scale = (self.tb_sens / self.sens) if self.sens > 1e-3 else 1.0
                    self._tb_sent_moves.append(
                        (send_ts + self.tb_render_s, px_x * fly_scale, px_y * fly_scale)
                    )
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
        self.enabled = False
        self.title = title
        self._no_topmost = no_topmost
        self._topmost_done = False
        self._topmost_warned = False
        self._topmost_attempts = [0.3, 0.6, 1.0, 1.5, 2.5]
        self._t_run0 = time.perf_counter()
        self._preview_due = 0.0
        self._preview_dt = 0.0
        self._closed = True
        if enabled:
            self.set_enabled(True)

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self.enabled:
            return
        if flag:
            self.enabled = True
            self._closed = False
            self._topmost_done = False
            self._topmost_warned = False
            self._topmost_attempts = [0.3, 0.6, 1.0, 1.5, 2.5]
            self._t_run0 = time.perf_counter()
            self._preview_due = 0.0
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            set_dark_titlebar(self.title)
        else:
            self.enabled = False
            self._closed = True
            try:
                cv2.destroyWindow(self.title)
            except Exception:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            try:
                cv2.waitKey(1)
            except Exception:
                pass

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

        vis = vis.copy()
        h, w = vis.shape[:2]
        cx0, cy0 = w // 2, h // 2

        def _clip_rect(r):
            return (
                max(0, min(w - 1, round(r[0]))),
                max(0, min(h - 1, round(r[1]))),
                max(0, min(w - 1, round(r[2]))),
                max(0, min(h - 1, round(r[3]))),
            )

        # 1) Raw YOLO detection boxes.
        draw(vis, boxes, scores, classes, names)

        # 2) Triggerbot real silhouette contours (or geometric fallback) & lead arrows.
        tb_enabled = bool(aim is not None and (aim.lmb_on or aim.rmb_on))
        if tb_enabled:
            for kind, geom, raw_c, pred_c, hit_any in aim._debug_tb_zones:
                if kind == "mask" and geom:
                    col = (0, 60, 255) if hit_any else (0, 255, 80)
                    cv2.drawContours(vis, geom, -1, col, 2 if hit_any else 1, cv2.LINE_AA)
                elif kind == "rect":
                    h_rect, t_rect, hit_h, hit_t = geom
                    tx1, ty1, tx2, ty2 = _clip_rect(t_rect)
                    hx1, hy1, hx2, hy2 = _clip_rect(h_rect)
                    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2),
                                  (0, 60, 255) if hit_t else (100, 220, 100),
                                  2 if hit_t else 1)
                    cv2.rectangle(vis, (hx1, hy1), (hx2, hy2),
                                  (0, 60, 255) if hit_h else (255, 220, 0),
                                  2 if hit_h else 1)
                if math.hypot(pred_c[0] - raw_c[0], pred_c[1] - raw_c[1]) >= 2.0:
                    p0 = (max(0, min(w - 1, round(raw_c[0]))), max(0, min(h - 1, round(raw_c[1]))))
                    p1 = (max(0, min(w - 1, round(pred_c[0]))), max(0, min(h - 1, round(pred_c[1]))))
                    cv2.arrowedLine(vis, p0, p1, (255, 80, 255), 1, cv2.LINE_AA, tipLength=0.35)

        # 3) Screen-center crosshair + latency-compensated trigger crosshair.
        tb_firing = bool(aim is not None and (aim._lmb_held or aim._rmb_held or aim._debug_tb_hit))
        xh_col = (0, 60, 255) if tb_firing else (230, 230, 230)
        cv2.line(vis, (cx0 - 6, cy0), (cx0 + 6, cy0), (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(vis, (cx0, cy0 - 6), (cx0, cy0 + 6), (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(vis, (cx0 - 6, cy0), (cx0 + 6, cy0), xh_col, 1, cv2.LINE_AA)
        cv2.line(vis, (cx0, cy0 - 6), (cx0, cy0 + 6), xh_col, 1, cv2.LINE_AA)

        if tb_enabled and aim._debug_tb_cx is not None:
            ex, ey = aim._debug_tb_cx
            if math.hypot(ex - w * 0.5, ey - h * 0.5) >= 1.5:
                ep = (max(0, min(w - 1, round(ex))), max(0, min(h - 1, round(ey))))
                cv2.line(vis, (cx0, cy0), ep, (255, 80, 255), 1, cv2.LINE_AA)
                cv2.circle(vis, ep, 3, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(vis, ep, 2, (255, 80, 255), -1, cv2.LINE_AA)

        # 4) Aim lock marker.
        if aim is not None:
            point = aim.debug_raw
            if aim.armed and point is not None:
                marker = (round(point[0]), round(point[1]))
                cv2.line(vis, (cx0, cy0), marker, (255, 255, 0), 1, cv2.LINE_AA)
                cv2.circle(vis, marker, 3, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(vis, marker, 2, (255, 255, 0), -1, cv2.LINE_AA)

        # 5) Crisp translucent HUD bars (top & bottom).
        top_h = 66 if aim is not None else 46
        vis[0:top_h, :] = (vis[0:top_h, :].astype(np.uint16) * 45 // 100).astype(np.uint8)
        cv2.putText(vis, f"{det_ep_tag} sync  {fps:.0f} FPS  {len(boxes)} obj",
                    (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 255, 110), 1, cv2.LINE_AA)
        cv2.putText(vis, f"cap {ms_cap:.1f}  inf {ms_inf:.1f}  draw {ms_draw:.1f}  loop {ms_loop:.1f} ms",
                    (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 235, 185), 1, cv2.LINE_AA)

        if aim is not None:
            aim_tag = f"HK{aim._active_profile + 1}:ARM" if aim.armed else f"HK{aim._active_profile + 1}:IDLE"
            if not tb_enabled:
                tb_tag, tb_col = "TB:OFF", (160, 160, 160)
            elif now < aim._tb_suppress_until:
                rem_q = max(0.0, aim._tb_suppress_until - now)
                tag_k = aim._tb_pause_reason or "Q"
                tb_tag, tb_col = f"TB:{tag_k} {rem_q:.1f}s", (0, 210, 255)
            elif aim._lmb_held or aim._rmb_held:
                tb_tag, tb_col = "TB:FIRE", (60, 90, 255)
            elif aim._debug_tb_hit:
                tb_tag, tb_col = "TB:HIT", (0, 210, 255)
            elif aim.lmb_on and aim.rmb_on:
                tb_tag, tb_col = "TB:L+R", (80, 255, 130)
            elif aim.rmb_on:
                tb_tag, tb_col = "TB:RMB", (80, 255, 130)
            else:
                tb_tag, tb_col = "TB:ON", (80, 255, 130)
            gate_ok = aim._debug_tb_gate_ok if tb_enabled else (aim.fg is None or aim.fg.allow())
            gate_tag = "GATE:OK" if gate_ok else "GATE:BLOCK"
            hud_col = (tb_col if (tb_enabled and (now < aim._tb_suppress_until
                                                  or aim._lmb_held or aim._rmb_held or aim._debug_tb_hit))
                       else ((120, 235, 140) if gate_ok else (60, 165, 255)))
            cv2.putText(vis, f"{aim_tag}   {tb_tag}   {gate_tag}",
                        (10, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.43, hud_col, 1, cv2.LINE_AA)

            vis[h - 20:h, :] = (vis[h - 20:h, :].astype(np.uint16) * 45 // 100).astype(np.uint8)
            if aim.observe_only:
                legend, color = "OBSERVE ONLY - NO MOUSE OUTPUT", (255, 255, 0)
            elif tb_enabled:
                legend, color = "YOLO:org  MASK:grn  LEAD:mag  HIT:red", (215, 220, 230)
            else:
                legend, color = "TRACK | RAW point (yellow)", (205, 210, 220)
            cv2.putText(vis, legend, (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, color, 1, cv2.LINE_AA)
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



_UI_U32 = None
_UI_K32 = None


def _get_ui_u32():
    global _UI_U32
    if _UI_U32 is None and sys.platform == "win32":
        u32 = ctypes.WinDLL("user32")
        u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u32.GetAsyncKeyState.restype = ctypes.c_short
        _UI_U32 = u32
    return _UI_U32


def _get_ui_k32():
    global _UI_K32
    if _UI_K32 is None and sys.platform == "win32":
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        _UI_K32 = k32
    return _UI_K32


def _is_vk_down(vk: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        u32 = _get_ui_u32()
        return bool(u32 is not None and (u32.GetAsyncKeyState(vk) & 0x8000))
    except Exception:
        return False


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0 or sys.platform != "win32":
        return True
    try:
        from ctypes import wintypes
        k32 = _get_ui_k32()
        if k32 is None:
            return True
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
        u32 = ctypes.WinDLL("user32")
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        hwnd = u32.GetParent(root.winfo_id()) or root.winfo_id()
        dwm = ctypes.WinDLL("dwmapi")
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
        self._u32 = None
        self._k32 = None
        self._dwm = None
        self._init_win32_apis()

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
            self.root.destroy()

    def _init_win32_apis(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes
            u32 = ctypes.WinDLL("user32")
            k32 = ctypes.WinDLL("kernel32")
            dwm = ctypes.WinDLL("dwmapi")
            u32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
            u32.GetAncestor.restype = wintypes.HWND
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
            u32.ClipCursor.argtypes = [ctypes.c_void_p]
            u32.ClipCursor.restype = wintypes.BOOL
            u32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
            u32.SetCursorPos.restype = wintypes.BOOL
            u32.IsWindow.argtypes = [wintypes.HWND]
            u32.IsWindow.restype = wintypes.BOOL
            dwm.DwmSetWindowAttribute.argtypes = [
                wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
            ]
            dwm.DwmSetWindowAttribute.restype = ctypes.c_long
            self._u32 = u32
            self._k32 = k32
            self._dwm = dwm
        except Exception:
            self._u32 = self._k32 = self._dwm = None

    def _panel_hwnd_win32(self):
        from ctypes import wintypes
        raw = wintypes.HWND(self.root.winfo_id())
        if self._u32 is None:
            return raw
        return self._u32.GetAncestor(raw, 2) or raw  # GA_ROOT = 2

    def _force_foreground_win32(self, target_hwnd) -> bool:
        u32, k32 = self._u32, self._k32
        if u32 is None or k32 is None:
            return False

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
        if sys.platform != "win32" or self._u32 is None:
            return
        try:
            u32 = self._u32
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
        if not self._visible or sys.platform != "win32" or self._u32 is None:
            return
        try:
            u32 = self._u32
            panel_hwnd = self._panel_hwnd_win32()
            if u32.GetForegroundWindow() != panel_hwnd:
                self._force_foreground_win32(panel_hwnd)
            u32.ClipCursor(None)
        except Exception:
            pass

    def _restore_prev_focus(self) -> None:
        if sys.platform != "win32" or not self._prev_fg_hwnd or self._u32 is None:
            return
        try:
            u32 = self._u32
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
        self._activate_win32_focus(move_cursor=True)
        try:
            self.root.focus_force()
        except Exception:
            pass
        self.root.after(60, self._ensure_panel_focus)

    def hide(self) -> None:
        self._stop_key_listen(restore_label=True)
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
                self.root.destroy()
                return
        self.root.after(40, self._poll_embedded)

    def _apply_win11_round_corners(self) -> None:
        if sys.platform != "win32" or self._dwm is None:
            return
        try:
            from ctypes import wintypes
            hwnd = self._panel_hwnd_win32()
            dwm = self._dwm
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
            row.pack(fill="x", pady=(18 if is_first else 0, 20 if is_last else 16))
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

        self._add_divider(body)

        # ---- PREVIEW / TRIGGERBOT / SHIFT PAUSE / RMB ON / MMB ON Toggles ----
        self._toggle_canvases: dict[str, tk.Canvas] = {}
        toggle_specs = (
            ("show", "PREVIEW"),
            ("lmb_on", "TRIGGERBOT"),
            ("shift_pause", "SHIFT PAUSE"),
            ("rmb_on", "RMB ON"),
            ("mmb_on", "MMB ON"),
        )
        for idx, (tkey, tlabel) in enumerate(toggle_specs):
            is_first = idx == 0
            is_last = idx == len(toggle_specs) - 1
            trow = tk.Frame(body, bg=self.BG, padx=26, pady=0)
            trow.pack(fill="x", pady=(16 if is_first else 12, 20 if is_last else 0))
            trow.bind("<ButtonPress-1>", self._start_drag)
            trow.bind("<B1-Motion>", self._on_drag)

            tlbl = tk.Label(
                trow, text=tlabel, bg=self.BG, fg=self.LABEL_FG,
                font=(self.FONT, 9), anchor="w", cursor="hand2",
            )
            tlbl.pack(side="left")

            tcan = tk.Canvas(
                trow, width=36, height=20, bg=self.BG,
                highlightthickness=0, bd=0, cursor="hand2",
            )
            tcan.pack(side="right")
            self._toggle_canvases[tkey] = tcan

            tlbl.bind("<Button-1>", lambda _e, k=tkey: self._toggle_flag(k))
            tcan.bind("<Button-1>", lambda _e, k=tkey: self._toggle_flag(k))

        self.root.bind("<Control-s>", lambda _e: self._save())

    def _draw_toggles(self) -> None:
        for key, c in self._toggle_canvases.items():
            c.delete("all")
            on = bool(int(float(self._state.get(key, 0))))
            bg = self.ACCENT if on else self.TRACK_BG
            c.create_oval(1, 1, 19, 19, fill=bg, outline="")
            c.create_oval(17, 1, 35, 19, fill=bg, outline="")
            c.create_rectangle(10, 1, 26, 19, fill=bg, outline="")
            kx = 26 if on else 10
            c.create_oval(kx - 7, 3, kx + 7, 17, fill="#ffffff" if on else "#9aa0b4", outline="")

    def _toggle_flag(self, key: str) -> None:
        cur = int(float(self._state.get(key, 0)))
        self._state[key] = 0 if cur else 1
        self._draw_toggles()
        self._save()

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

    def _sync_controls_from_state(self) -> None:
        p = self._profile
        vk = int(float(self._state.get(p, 0)))
        self._key_lbl.configure(text=format_vk(vk))
        self._sliders["fov"].set(float(self._state.get(f"{p}_fov", 25.0)))
        self._sliders["sens"].set(float(self._state.get(f"{p}_sens", 2.5)))
        self._sliders["gain"].set(float(self._state.get(f"{p}_gain", 2.9)))
        self._sliders["tau"].set(float(self._state.get("tau", 25.0)))
        self._sliders["aimh"].set(float(self._state.get(f"{p}_aimh", 15.0)))
        self._draw_toggles()

    def _load_into_ui(self, initial: bool = False) -> None:
        try:
            self._state = load_aim_settings(self.config_path, create_if_missing=initial)
        except Exception:
            self._state = dict(AIM_DEFAULTS)
        self._sync_controls_from_state()

    def _save(self) -> None:
        try:
            self._state["enabled"] = 1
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
    p.add_argument("--crop", type=int, default=None,
                   help="capture crop size in pixels for FOV circle scale (0/omitted = auto)")
    return p.parse_args(argv)


def ui_main(argv: Optional[list[str]] = None) -> None:
    here = Path(__file__).resolve().parent
    args = parse_ui_args(here, argv)
    crop_px = resolve_crop_and_scale(0, args.crop)[0]
    ConfigPanel(
        Path(args.config),
        embedded=bool(args.embedded),
        parent_pid=int(args.parent_pid),
        crop=int(crop_px),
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
        if args.fps is not None:
            aim_settings["fps"] = max(0, min(360, int(args.fps)))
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

    crop_px, res_scale = resolve_crop_and_scale(args.monitor, args.crop)

    # Launch the built-in Insert-toggled menu in an isolated process (zero GIL contention).
    menu_proc: Optional[subprocess.Popen] = None
    if not args.no_menu:
        menu_proc = _launch_embedded_menu(entry, config_path, crop=crop_px)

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
    log_enabled = float(aim_settings.get("log_s", 0)) > 0
    det.prof = log_enabled

    fps0 = int(float(aim_settings["fps"]))
    cfg = CaptureCfg(monitor=args.monitor, crop=crop_px, fps=fps0)

    aim, aim_conf = create_aim(args, aim_settings)
    if aim is not None:
        aim.nominal_dt = (1.0 / cfg.fps) if cfg.fps > 0 else (1.0 / 240.0)
        aim.res_scale = res_scale

    preview = PreviewWindow(
        enabled=bool(args.show or int(float(aim_settings.get("show", 0)))),
        no_topmost=args.no_topmost,
    )
    atexit.register(preview.close)

    n, t0, fps = 0, time.perf_counter(), 0.0
    ms_cap = ms_inf = ms_draw = ms_loop = 0.0
    idle_dt = 1.0 / max(1000.0, 3.0 * (cfg.fps if cfg.fps > 0 else 240.0))
    stats = LoopStats(time.perf_counter(), enabled=log_enabled)
    infer_dt = (1.0 / int(cfg.fps)) if cfg.fps > 0 else 0.0
    t_inf = -1e9
    next_due: Optional[float] = None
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
            if args.fps is not None:
                new_s["fps"] = max(0, min(360, int(args.fps)))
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
        if new_log_enabled != det.prof:
            det.prof_take()
        det.prof = new_log_enabled
        stats.set_enabled(new_log_enabled, now)
        if aim is not None:
            AimAssist.apply_settings(aim, new_s)
            aim_conf = new_conf
        preview.set_enabled(bool(int(float(new_s.get("show", 0)))))
        if new_fps != old_fps:
            print(f"[config] fps changed ({old_fps} -> {new_fps}); restart required to apply capture FPS")

    try:
        with ScreenCapture(cfg) as cap:
            capture_hz = cap.capture_fps
            preview.configure_rate(capture_hz, args.preview_fps)
            if cap.has_blocking_dxgi:
                capture_label = f"{cap.cam_name}-evt {capture_hz}Hz"
            elif cap.is_sync_dxgi:
                capture_label = f"{cap.cam_name}-sync {capture_hz}Hz"
            elif cap.cam_name is not None:
                capture_label = f"{cap.cam_name} {capture_hz}Hz"
            else:
                capture_label = "MSS"
            infer_label = f"{cfg.fps}Hz" if cfg.fps > 0 else "uncapped"
            if aim is not None:
                aim.fg = ForegroundGate(args.target_process, args.target_title, cap.box,
                                        enabled=not args.no_foreground_check,
                                        class_name=args.target_class)
            gate_label = aim.fg.describe() if (aim is not None and aim.fg is not None) else "off"
            raw_label = "on" if (aim is not None and aim.raw_mouse_ok) else "off"
            menu_label = "Insert" if menu_proc is not None else "off"
            tb_sens_label = (
                f" | tb_sens {aim.tb_sens:g} | tb_render {aim.tb_render_s * 1e3:g}ms"
                f" | tb_cd {aim.tb_cooldown_s * 1e3:g}ms | tb_assist {aim.tb_assist_s * 1e3:g}ms"
                if aim is not None else ""
            )
            print(
                f"[init] {model.name} ({det.ep_tag}) | {capture_label} -> {infer_label} | "
                f"{cap.box[2]}x{cap.box[3]} ({res_scale:.2f}x) | conf {configured_conf:g} (det {det.conf:g})\n"
                f"[init] gate: {gate_label} | raw: {raw_label} | menu: {menu_label}{tb_sens_label}",
                flush=True,
            )

            # Start telemetry cleanly after capture/model init so startup time
            # never biases the first window's fps or runDuty.
            det.prof_take()
            stats.reset(time.perf_counter(), idle=False)
            idle_reset = False
            while True:
                t_loop = time.perf_counter()
                maybe_reload_config(t_loop)
                if aim is not None:
                    aim.update_rmb_hold()

                # Release GPU and pause only the Python-side capture reader while idle.
                if (aim is not None and not preview.enabled
                        and (aim.has_binding() or aim.lmb_on or aim.rmb_on)
                        and not aim.needs_inference()):
                    if not idle_reset:
                        aim._tb_reset()
                        aim.release_tb()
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
                    next_due = None
                    idle_reset = False

                preview.maybe_set_topmost(t_loop)

                # MSS / 按需直抓 / 手动降频推理时按固定相位 next_due 节流，避免 grab + sleep 误差累加掉帧
                need_pace = cap.is_mss or (cap.is_sync_dxgi and cfg.fps > 0) or (0 < cfg.fps < capture_hz)
                if need_pace and next_due is not None:
                    while True:
                        now_p = time.perf_counter()
                        wait = next_due - now_p
                        if wait <= 0.0:
                            break
                        # Inter-frame high-frequency DXGI triggerbot polling during YOLO pacing gap
                        # (zero extra GPU inference; runs at monitor refresh rate when enemy is nearby).
                        if (wait >= 0.0025 and cap.is_sync_dxgi
                                and aim is not None and aim.can_fast_trigger(now_p)):
                            sub_f, sub_ts = cap.grab_nowait()
                            if sub_f is not None:
                                aim.fast_trigger(sub_f, sub_ts, _checked=True)
                                continue
                            if wait > 0.002:
                                time.sleep(min(0.001, wait - 0.0015))
                            else:
                                time.sleep(0)
                        elif wait > 0.002:
                            time.sleep(wait - 0.0015)
                        else:
                            time.sleep(0)

                t = time.perf_counter()
                # 适当放大等待超时，避免反复空转再进 idle sleep；有新帧会立即返回
                grab_timeout = 0.004 if preview.enabled else 0.010
                flush_stale = 0.0015 if cap.has_blocking_dxgi else 0.0
                frame, frame_ts = cap.grab(timeout=grab_timeout, flush_stale_s=flush_stale)
                grab_t = time.perf_counter()
                grab_ms = (grab_t - t) * 1e3
                ms_cap = ema(ms_cap, grab_ms)
                new_frame = frame is not None
                if new_frame and (grab_t - frame_ts) > 0.120:
                    # Do not infer/control from a stale frame. With provider timestamps
                    # this checks capture age; read-time fallbacks cannot expose hidden driver-side age.
                    frame = None
                    new_frame = False
                    stats.on_drop()
                if new_frame:
                    if need_pace:
                        if cap.timestamp_mode == "provider":
                            lead = 0.0005 if cap.has_blocking_dxgi else -0.0003
                            next_due = frame_ts + infer_dt - lead
                            min_due = grab_t + max(0.002, infer_dt * 0.5)
                            if next_due < min_due:
                                next_due = min_due
                        elif next_due is None or next_due + infer_dt <= t:
                            next_due = t + infer_dt
                        else:
                            next_due += infer_dt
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
                        if len(boxes):
                            boxes, scores, classes = filter_nameplates(
                                staged, boxes, scores, classes, res_scale=res_scale
                            )
                    except Exception as e:
                        infer_failures += 1
                        stats.on_drop()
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
                    if need_pace:
                        # Always give the GPU >=3.5ms breathing room after a slow inference
                        # to prevent back-to-back DML submissions from triggering a 30-50ms queue spiral.
                        gpu_cool_due = result_t + 0.0035
                        if next_due is None or next_due < gpu_cool_due:
                            next_due = gpu_cool_due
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
                        aim.update_trigger(boxes, scores, vis.shape[1], vis.shape[0], aim_conf,
                                           frame_ts=frame_ts, frame=vis,
                                           want_debug=preview.enabled)
                        aim.step(boxes, scores, vis.shape[1], vis.shape[0], aim_conf,
                                 frame_ts=frame_ts)
                    # Record true frame-to-control e2e latency after aim.step().
                    stats.on_frame_age(max(0.0, (time.perf_counter() - frame_ts) * 1e3))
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
                if stats.report_if_due(time.perf_counter(), log_s, cfg.fps, det, aim,
                                       ts_mode=cap.timestamp_mode):
                    # Avoid letting stdout flush time pollute the next frame's gap.
                    t_inf = -1e9
                    next_due = None
                ms_loop = ema(ms_loop, (time.perf_counter() - t_loop) * 1e3)
    finally:
        if aim is not None:
            aim.close()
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