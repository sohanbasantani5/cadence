"""Native Windows low-level keyboard hook (WH_KEYBOARD_LL) for Hold, Toggle, Escape, and Win+1/2/3 shortcuts."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

from cadence.config import get_app_data_dir

_LOG = logging.getLogger("cadence.hotkeys")
if not _LOG.handlers:
    _LOG.setLevel(logging.INFO)
    _handler = logging.FileHandler(get_app_data_dir() / "cadence.log", encoding="utf-8")
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _LOG.addHandler(_handler)
    _LOG.propagate = False  # don't double-log through the root cadence handler

# Virtual key map for common keys and modifiers on Windows
VK_MAP: dict[str, int] = {
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "backspace": 0x08,
    "capslock": 0x14,
    "shift": 0x10,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "ctrl": 0x11,
    "control": 0x11,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "alt": 0x12,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "win": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "meta": 0x5B,
    "`": 0xC0,
    "grave": 0xC0,
}

# Add digits 0-9, letters A-Z, and F1-F12
for _d in range(10):
    VK_MAP[str(_d)] = 0x30 + _d
for _i in range(26):
    VK_MAP[chr(ord("a") + _i)] = 0x41 + _i
for _f in range(1, 13):
    VK_MAP[f"f{_f}"] = 0x6F + _f

MODIFIER_CANONICAL: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "lctrl": "ctrl",
    "rctrl": "ctrl",
    "alt": "alt",
    "lalt": "alt",
    "ralt": "alt",
    "shift": "shift",
    "lshift": "shift",
    "rshift": "shift",
    "win": "win",
    "lwin": "win",
    "rwin": "win",
    "meta": "win",
    "super": "win",
}

VK_TO_MODIFIER: dict[int, str] = {
    0x10: "shift",
    0xA0: "shift",
    0xA1: "shift",
    0x11: "ctrl",
    0xA2: "ctrl",
    0xA3: "ctrl",
    0x12: "alt",
    0xA4: "alt",
    0xA5: "alt",
    0x5B: "win",
    0x5C: "win",
}


@dataclass(frozen=True)
class HotkeyBinding:
    modifiers: frozenset[str]
    trigger_vk: int | None  # None means modifier-only shortcut (e.g. just "win")
    raw: str

    def matches(self, active_mods: set[str], vk: int) -> bool:
        if self.trigger_vk is None:
            return active_mods == self.modifiers and VK_TO_MODIFIER.get(vk) in self.modifiers
        return vk == self.trigger_vk and self.modifiers.issubset(active_mods) and len(active_mods) == len(self.modifiers)


def parse_hotkey(spec: str) -> HotkeyBinding | None:
    """Parse strings like 'win+1', 'alt+2', 'ctrl+shift+space', 'win', or 'esc'."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        return None
    mods: set[str] = set()
    trigger_vk: int | None = None
    for part in parts:
        if part in MODIFIER_CANONICAL:
            mods.add(MODIFIER_CANONICAL[part])
        elif part in VK_MAP:
            trigger_vk = VK_MAP[part]
        else:
            return None
    if trigger_vk is None and not mods:
        return None
    return HotkeyBinding(modifiers=frozenset(mods), trigger_vk=trigger_vk, raw=spec.lower())


class GlobalHotkeyManager:
    """Intercepts Windows global hotkeys (including Win+1/2/3) on a dedicated Win32 message thread."""

    def __init__(
        self,
        *,
        on_hold_start: Callable[[], None],
        on_hold_stop: Callable[[], None],
        on_toggle: Callable[[], None],
        on_cancel: Callable[[], None],
        on_copy_last: Callable[[], None],
        on_open_app: Callable[[], None],
        is_recording_fn: Callable[[], bool],
    ) -> None:
        self.on_hold_start = on_hold_start
        self.on_hold_stop = on_hold_stop
        self.on_toggle = on_toggle
        self.on_cancel = on_cancel
        self.on_copy_last = on_copy_last
        self.on_open_app = on_open_app
        self.is_recording_fn = is_recording_fn

        self._lock = threading.RLock()
        self._bindings: dict[str, HotkeyBinding | None] = {
            "hold": parse_hotkey("alt+1"),
            "toggle": parse_hotkey("alt+2"),
            "cancel": parse_hotkey("esc"),
            "copy_last": parse_hotkey("alt+3"),
            "open_app": parse_hotkey("alt+shift+c"),
        }
        self._active_mods: set[str] = set()
        self._hold_active = False
        self._pressed_triggers: set[int] = set()
        # Physical key-down tracking makes key-repeat filtering independent of
        # whether a matching keyup was ever delivered (e.g. focus changes).
        self._down_vks: set[int] = set()
        self._last_fire: dict[str, float] = {}
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._running = False

    def update_bindings(self, mapping: dict[str, str]) -> None:
        with self._lock:
            for name, spec in mapping.items():
                if name in self._bindings:
                    self._bindings[name] = parse_hotkey(spec)
            _LOG.info("bindings updated: %s", {k: (v.raw if v else None) for k, v in self._bindings.items()})

    def start(self) -> None:
        if os.name != "nt":
            return
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._run_win32_loop, name="CadenceHotkeyHook", daemon=True)
            self._thread.start()
            _LOG.info("hotkey hook thread started")

    def stop(self) -> None:
        if os.name != "nt":
            return
        with self._lock:
            self._running = False
            tid = self._thread_id
        if tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(tid, 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass

    def _run_win32_loop(self) -> None:  # pragma: no cover - Windows-only hook
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            self._thread_id = kernel32.GetCurrentThreadId()

            WH_KEYBOARD_LL = 13
            WM_KEYDOWN = 0x0100
            WM_KEYUP = 0x0101
            WM_SYSKEYDOWN = 0x0104
            WM_SYSKEYUP = 0x0105

            class KBDLLHOOKSTRUCT(ctypes.Structure):
                _fields_ = [
                    ("vkCode", ctypes.c_uint32),
                    ("scanCode", ctypes.c_uint32),
                    ("flags", ctypes.c_uint32),
                    ("time", ctypes.c_uint32),
                    ("dwExtraInfo", ctypes.c_size_t),
                ]

            HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
            HHOOK = getattr(wintypes, "HHOOK", ctypes.c_void_p)
            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
            user32.SetWindowsHookExW.restype = HHOOK
            user32.CallNextHookEx.argtypes = [HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
            user32.CallNextHookEx.restype = ctypes.c_ssize_t
            user32.UnhookWindowsHookEx.argtypes = [HHOOK]
            user32.UnhookWindowsHookEx.restype = wintypes.BOOL
            user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
            user32.GetMessageW.restype = wintypes.BOOL

            def low_level_proc(n_code: int, w_param: int, l_param: int) -> int:
                if n_code == 0:
                    kb = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    vk = int(kb.vkCode)
                    is_down = w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)
                    is_up = w_param in (WM_KEYUP, WM_SYSKEYUP)
                    if self._handle_key_event(vk, is_down=is_down, is_up=is_up):
                        return 1  # Swallow matched shortcut so Windows taskbar doesn't hijack Win+1
                return user32.CallNextHookEx(None, n_code, w_param, l_param)

            callback = HOOKPROC(low_level_proc)
            hook_id = user32.SetWindowsHookExW(WH_KEYBOARD_LL, callback, None, 0)
            if not hook_id:
                hook_id = user32.SetWindowsHookExW(WH_KEYBOARD_LL, callback, kernel32.GetModuleHandleW(None), 0)
            if not hook_id:
                _LOG.error("SetWindowsHookExW failed, last_error=%s", ctypes.get_last_error())
                return
            _LOG.info("keyboard hook installed: hook_id=%s", hook_id)

            msg = wintypes.MSG()
            try:
                while self._running and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
            finally:
                user32.UnhookWindowsHookEx(hook_id)
                _LOG.info("keyboard hook uninstalled")
        except Exception:
            _LOG.exception("hotkey hook exception")

    def _debounce(self, name: str, *, repeating: bool, now: float, min_interval: float = 0.15) -> bool:
        """Fire once per physical press, with a short guard against double-firing."""
        if repeating:
            return False
        previous = self._last_fire.get(name, 0.0)
        if now - previous < min_interval:
            return False
        self._last_fire[name] = now
        return True

    def _handle_key_event(self, vk: int, *, is_down: bool, is_up: bool) -> bool:
        """Process a key transition. Returns True if the event should be suppressed."""
        with self._lock:
            mod = VK_TO_MODIFIER.get(vk)
            now = time.monotonic()
            if is_down:
                repeating = vk in self._down_vks
                self._down_vks.add(vk)
                if mod:
                    self._active_mods.add(mod)

                # Cancel (Escape) — only active while recording
                cancel_b = self._bindings.get("cancel")
                if (
                    cancel_b
                    and self.is_recording_fn()
                    and cancel_b.matches(self._active_mods, vk)
                    and self._debounce("cancel", repeating=repeating, now=now)
                ):
                    self._hold_active = False
                    threading.Thread(target=self.on_cancel, daemon=True).start()
                    return True

                # Hold to talk
                hold_b = self._bindings.get("hold")
                if hold_b and hold_b.matches(self._active_mods, vk):
                    _LOG.info("hold match vk=%s mods=%s", vk, self._active_mods)
                    if not self._hold_active and self._debounce(
                        "hold", repeating=repeating, now=now
                    ):
                        self._hold_active = True
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_hold_start, daemon=True).start()
                    return True

                # Single toggle (fire once per key press, ignore OS key-repeat)
                toggle_b = self._bindings.get("toggle")
                if toggle_b and toggle_b.matches(self._active_mods, vk):
                    _LOG.info("toggle match vk=%s mods=%s", vk, self._active_mods)
                    if self._debounce("toggle", repeating=repeating, now=now):
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_toggle, daemon=True).start()
                    return True

                # Copy last transcription
                copy_b = self._bindings.get("copy_last")
                if copy_b and copy_b.matches(self._active_mods, vk):
                    _LOG.info("copy-last match vk=%s mods=%s", vk, self._active_mods)
                    if self._debounce("copy_last", repeating=repeating, now=now):
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_copy_last, daemon=True).start()
                    return True

                # Open Cadence settings/window
                open_b = self._bindings.get("open_app")
                if open_b and open_b.matches(self._active_mods, vk):
                    if self._debounce("open_app", repeating=repeating, now=now):
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_open_app, daemon=True).start()
                    return True

            elif is_up:
                self._pressed_triggers.discard(vk)
                self._down_vks.discard(vk)
                if mod:
                    self._active_mods.discard(mod)

                # Release Hold-to-Talk as soon as any key in the hold binding is lifted
                hold_b = self._bindings.get("hold")
                if self._hold_active and hold_b:
                    lifted_trigger = hold_b.trigger_vk is not None and vk == hold_b.trigger_vk
                    lifted_mod = mod is not None and mod in hold_b.modifiers
                    if lifted_trigger or lifted_mod:
                        self._hold_active = False
                        threading.Thread(target=self.on_hold_stop, daemon=True).start()
                        return True
        return False
