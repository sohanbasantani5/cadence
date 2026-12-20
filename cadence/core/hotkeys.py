"""Cross-platform global hotkey manager: Win32 WH_KEYBOARD_LL on Windows, pynput on macOS & Linux."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

try:
    from ctypes import wintypes
except Exception:  # pragma: no cover - non-Windows hosts
    wintypes = None  # type: ignore[assignment]

from cadence.config import get_app_data_dir

_LOG = logging.getLogger("cadence.hotkeys")
if not _LOG.handlers:
    _LOG.setLevel(logging.INFO)
    _handler = logging.FileHandler(get_app_data_dir() / "cadence.log", encoding="utf-8")
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _LOG.addHandler(_handler)
    _LOG.propagate = False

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
    "option": 0x12,
    "win": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "meta": 0x5B,
    "cmd": 0x5B,
    "super": 0x5B,
    "`": 0xC0,
    "grave": 0xC0,
}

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
    "option": "alt",
    "shift": "shift",
    "lshift": "shift",
    "rshift": "shift",
    "win": "win",
    "lwin": "win",
    "rwin": "win",
    "meta": "win",
    "cmd": "win",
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
    trigger_vk: int | None
    raw: str

    def matches(self, active_mods: set[str], vk: int) -> bool:
        if self.trigger_vk is None:
            return active_mods == self.modifiers and VK_TO_MODIFIER.get(vk) in self.modifiers
        return vk == self.trigger_vk and self.modifiers.issubset(active_mods) and len(active_mods) == len(self.modifiers)


def parse_hotkey(spec: str) -> HotkeyBinding | None:
    """Parse strings like 'win+1', 'alt+2', 'cmd+1', 'ctrl+shift+space', 'win', or 'esc'."""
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


# ----------------------------------------------------------------------
# Shortcut validation (used by the shortcut recorder buttons)
# ----------------------------------------------------------------------

# (settings key, label) in display order
SHORTCUT_ACTIONS: tuple[tuple[str, str], ...] = (
    ("hotkey_hold", "Hold to talk"),
    ("hotkey_toggle", "Toggle dictation"),
    ("hotkey_cancel", "Cancel"),
    ("hotkey_copy_last", "Copy last transcript"),
    ("hotkey_open_app", "Open Cadence"),
)
SHORTCUT_LABELS: dict[str, str] = dict(SHORTCUT_ACTIONS)

# The global hook swallows a matched combination, so these would break everyday typing,
# copy/paste or the OS if Cadence took them over.
RESERVED_SHORTCUTS = frozenset({
    "ctrl+c", "ctrl+v", "ctrl+x", "ctrl+z", "ctrl+y", "ctrl+a", "ctrl+s",
    "alt+f4", "alt+tab", "ctrl+alt+delete", "win+l", "win+d", "win+e", "win+r",
})

_MOD_ORDER = ("ctrl", "alt", "shift", "win")


def normalize_shortcut(spec: str) -> str | None:
    """Canonical form: lowercase, modifiers in ctrl/alt/shift/win order, then one key."""
    binding = parse_hotkey(spec)
    if binding is None:
        return None
    key = ""
    for part in (p.strip().lower() for p in spec.split("+") if p.strip()):
        if part not in MODIFIER_CANONICAL:
            key = "esc" if part == "escape" else part
    mods = [m for m in _MOD_ORDER if m in binding.modifiers]
    return "+".join([*mods, key] if key else mods)


def validate_shortcut(action: str, spec: str, others: dict[str, str]) -> str | None:
    """Return a user-facing reason the shortcut can't be used, or None when it is fine.

    ``action`` is the settings key being edited; ``others`` maps every settings key to its
    current shortcut (the edited action is ignored when checking for conflicts).
    """
    norm = normalize_shortcut(spec)
    binding = parse_hotkey(norm) if norm else None
    if binding is None:
        return "That key can't be used as a shortcut."
    if binding.trigger_vk is None:
        return "Add a regular key (like Space or 2) to the combination."
    if not binding.modifiers and action != "hotkey_cancel":
        return "Add a modifier (Ctrl, Shift, Alt or Win) so normal typing isn't affected."
    if norm in RESERVED_SHORTCUTS:
        return "That combination is reserved by Windows or common apps."
    for other_action, other_spec in others.items():
        if other_action == action or other_action not in SHORTCUT_LABELS:
            continue
        if normalize_shortcut(other_spec or "") == norm:
            return f"Already used for \u201c{SHORTCUT_LABELS[other_action]}\u201d."
    return None


def vk_to_key_name(vk: int) -> str | None:
    """Reverse VK_MAP for a non-modifier key (native Windows virtual-key code -> name)."""
    for name in ("esc", "space", "tab", "enter", "backspace", "capslock", "`"):
        if VK_MAP[name] == vk:
            return name
    if 0x30 <= vk <= 0x39:
        return str(vk - 0x30)
    if 0x41 <= vk <= 0x5A:
        return chr(ord("a") + vk - 0x41)
    if 0x70 <= vk <= 0x7B:
        return f"f{vk - 0x6F}"
    return None


def _pynput_key_to_vk(key) -> int | None:
    """Map a pynput Key / KeyCode on macOS or Linux into our unified VK_MAP codes."""
    name = getattr(key, "name", None)
    if name:
        n = str(name).lower()
        mapping = {
            "esc": 0x1B,
            "space": 0x20,
            "tab": 0x09,
            "enter": 0x0D,
            "backspace": 0x08,
            "caps_lock": 0x14,
            "shift": 0x10,
            "shift_l": 0xA0,
            "shift_r": 0xA1,
            "ctrl": 0x11,
            "ctrl_l": 0xA2,
            "ctrl_r": 0xA3,
            "alt": 0x12,
            "alt_l": 0xA4,
            "alt_r": 0xA5,
            "alt_gr": 0xA5,
            "cmd": 0x5B,
            "cmd_l": 0x5B,
            "cmd_r": 0x5C,
        }
        if n in mapping:
            return mapping[n]
        if n in VK_MAP:
            return VK_MAP[n]
    char = getattr(key, "char", None)
    if char and isinstance(char, str):
        c = char.lower()
        if c in VK_MAP:
            return VK_MAP[c]
    return None


class GlobalHotkeyManager:
    """Intercepts global hotkeys on Windows (WH_KEYBOARD_LL), macOS (pynput/Quartz), and Linux (pynput/X11)."""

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
            "hold": parse_hotkey("ctrl+shift+space"),
            "toggle": parse_hotkey("ctrl+2"),
            "cancel": parse_hotkey("esc"),
            "copy_last": parse_hotkey("ctrl+shift+f9"),
            "open_app": parse_hotkey("ctrl+shift+f10"),
        }
        self._active_mods: set[str] = set()
        self._hold_active = False
        self._pressed_triggers: set[int] = set()
        self._down_vks: set[int] = set()
        self._last_fire: dict[str, float] = {}
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._pynput_listener = None
        self._running = False
        self._suspended = False

    def set_suspended(self, suspended: bool) -> None:
        """Pause dispatch while a shortcut recorder captures keys (capture must not trigger dictation)."""
        with self._lock:
            self._suspended = bool(suspended)
            if suspended:
                self._active_mods.clear()
                self._hold_active = False

    def is_suspended(self) -> bool:
        with self._lock:
            return self._suspended

    def update_bindings(self, mapping: dict[str, str]) -> None:
        with self._lock:
            for name, spec in mapping.items():
                if name in self._bindings:
                    self._bindings[name] = parse_hotkey(spec)
            _LOG.info("bindings updated: %s", {k: (v.raw if v else None) for k, v in self._bindings.items()})

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            if os.name == "nt":
                self._thread = threading.Thread(target=self._run_win32_loop, name="CadenceHotkeyHook", daemon=True)
                self._thread.start()
                _LOG.info("hotkey hook thread started (win32)")
            else:
                self._start_posix_listener()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            tid = self._thread_id
            listener = self._pynput_listener
            self._pynput_listener = None
        if os.name == "nt" and tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(tid, 0x0012, 0, 0)
            except Exception:
                pass
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass

    def _start_posix_listener(self) -> None:  # pragma: no cover - macOS/Linux live hook
        try:
            from pynput import keyboard as pynput_kb
        except ImportError:
            _LOG.warning("pynput not installed; global hotkeys unavailable on %s", sys.platform)
            return

        def _on_press(key) -> None:
            vk = _pynput_key_to_vk(key)
            if vk is not None:
                self._handle_key_event(vk, is_down=True, is_up=False)

        def _on_release(key) -> None:
            vk = _pynput_key_to_vk(key)
            if vk is not None:
                self._handle_key_event(vk, is_down=False, is_up=True)

        try:
            listener = pynput_kb.Listener(on_press=_on_press, on_release=_on_release)
            listener.daemon = True
            listener.start()
            self._pynput_listener = listener
            _LOG.info("global hotkey listener started (%s via pynput)", sys.platform)
        except Exception:
            _LOG.exception("failed to start %s hotkey listener", sys.platform)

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
                        return 1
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
        if repeating:
            return False
        previous = self._last_fire.get(name, 0.0)
        if now - previous < min_interval:
            return False
        self._last_fire[name] = now
        return True

    def _handle_key_event(self, vk: int, *, is_down: bool, is_up: bool) -> bool:
        with self._lock:
            if self._suspended:
                return False
            mod = VK_TO_MODIFIER.get(vk)
            now = time.monotonic()
            if is_down:
                repeating = vk in self._down_vks
                self._down_vks.add(vk)
                if mod:
                    self._active_mods.add(mod)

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

                hold_b = self._bindings.get("hold")
                if hold_b and hold_b.matches(self._active_mods, vk):
                    _LOG.info("hold match vk=%s mods=%s", vk, self._active_mods)
                    if not self._hold_active and self._debounce("hold", repeating=repeating, now=now):
                        self._hold_active = True
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_hold_start, daemon=True).start()
                    return True

                toggle_b = self._bindings.get("toggle")
                if toggle_b and toggle_b.matches(self._active_mods, vk):
                    _LOG.info("toggle match vk=%s mods=%s", vk, self._active_mods)
                    if self._debounce("toggle", repeating=repeating, now=now):
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_toggle, daemon=True).start()
                    return True

                copy_b = self._bindings.get("copy_last")
                if copy_b and copy_b.matches(self._active_mods, vk):
                    _LOG.info("copy-last match vk=%s mods=%s", vk, self._active_mods)
                    if self._debounce("copy_last", repeating=repeating, now=now):
                        self._pressed_triggers.add(vk)
                        threading.Thread(target=self.on_copy_last, daemon=True).start()
                    return True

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

                hold_b = self._bindings.get("hold")
                if self._hold_active and hold_b:
                    lifted_trigger = hold_b.trigger_vk is not None and vk == hold_b.trigger_vk
                    lifted_mod = mod is not None and mod in hold_b.modifiers
                    if lifted_trigger or lifted_mod:
                        self._hold_active = False
                        threading.Thread(target=self.on_hold_stop, daemon=True).start()
                        return True
        return False
