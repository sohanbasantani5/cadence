"""Cross-platform focus check and terminal-aware text injection (Windows UIA, macOS Accessibility, Linux X11/Mint)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

from cadence.config import get_cadence_logger

try:
    import pyperclip
except ImportError:  # pragma: no cover
    pyperclip = None

TERMINAL_EXECUTABLES: frozenset[str] = frozenset(
    {
        # Windows
        "windowsterminal.exe",
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
        "mintty.exe",
        "alacritty.exe",
        "wezterm-gui.exe",
        "hyper.exe",
        "conemu64.exe",
        "tabby.exe",
        "wt.exe",
        "code.exe",
        "cursor.exe",
        # macOS
        "terminal",
        "iterm2",
        "warp",
        "alacritty",
        "wezterm",
        "wezterm-gui",
        "kitty",
        # Linux / Linux Mint
        "gnome-terminal",
        "gnome-terminal-server",
        "mate-terminal",
        "xfce4-terminal",
        "konsole",
        "tilix",
        "terminator",
        "xterm",
        "code",
        "cursor",
    }
)
CHAT_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "whatsapp.exe", "discord.exe"})
BROWSER_EXECUTABLES = frozenset({"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe"})
BLOCKED_BROWSER_CONTROLS = frozenset(
    {"WindowControl", "TabItemControl", "ToolBarControl", "ButtonControl"}
)
ADDRESS_BAR_NAMES = ("address and search bar", "address bar", "search bar")

EDITABLE_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "EditControl",
        "DocumentControl",
        "ComboBoxControl",
        "RichEditControl",
    }
)


@dataclass
class FocusInfo:
    can_paste: bool
    is_terminal: bool
    app_name: str
    control_type: str
    reason: str = ""
    caret_detected: bool = False


def classify_focus_target(
    app_name: str,
    control_type: str,
    has_text_pattern: bool = False,
    caret_detected: bool = False,
) -> FocusInfo:
    exe = app_name.lower().strip()
    is_terminal = exe in TERMINAL_EXECUTABLES
    if is_terminal:
        return FocusInfo(
            can_paste=True,
            is_terminal=True,
            app_name=app_name,
            control_type=control_type or "Terminal",
            reason="Active terminal window",
            caret_detected=caret_detected,
        )
    if control_type in EDITABLE_CONTROL_TYPES or has_text_pattern:
        return FocusInfo(
            can_paste=True,
            is_terminal=False,
            app_name=app_name,
            control_type=control_type,
            reason="Editable input control focused",
            caret_detected=caret_detected,
        )
    return FocusInfo(
        can_paste=False,
        is_terminal=False,
        app_name=app_name,
        control_type=control_type,
        reason="No text field focused — stopped paste and saved to Cadence",
        caret_detected=caret_detected,
    )


def classify_browser_focus(
    app_name: str,
    control_type: str,
    control_name: str,
    *,
    has_keyboard_focus: bool = False,
    caret_detected: bool = False,
) -> FocusInfo | None:
    exe = app_name.lower().strip()
    if exe not in BROWSER_EXECUTABLES:
        return None

    name = control_name.lower()
    genuinely_focused = bool(has_keyboard_focus or caret_detected)

    if any(label in name for label in ADDRESS_BAR_NAMES):
        if control_type in {"EditControl", "ComboBoxControl"} and genuinely_focused:
            return classify_focus_target(app_name, control_type, True, caret_detected)
        return FocusInfo(
            can_paste=False,
            is_terminal=False,
            app_name=app_name,
            control_type=control_type,
            reason="Browser address bar not focused — saved to Cadence instead of pasting",
            caret_detected=caret_detected,
        )

    if control_type in BLOCKED_BROWSER_CONTROLS and not genuinely_focused:
        return FocusInfo(
            can_paste=False,
            is_terminal=False,
            app_name=app_name,
            control_type=control_type,
            reason="No text field focused — stopped paste and saved to Cadence",
            caret_detected=caret_detected,
        )
    return None


def _inspect_macos_window() -> FocusInfo:  # pragma: no cover - macOS live
    app_name = ""
    try:
        out = subprocess.run(
            [
                "osascript",
                "-e",
                'tell application "System Events" to get name of first application process whose frontmost is true',
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if out.returncode == 0:
            app_name = out.stdout.strip()
    except Exception:
        pass
    is_term = app_name.lower() in TERMINAL_EXECUTABLES
    return FocusInfo(
        can_paste=bool(app_name and app_name.lower() != "cadence"),
        is_terminal=is_term,
        app_name=app_name or "macOS",
        control_type="Terminal" if is_term else "macOSApp",
        reason="Active macOS window",
    )


def _inspect_linux_window() -> FocusInfo:  # pragma: no cover - Linux live
    app_name = ""
    if shutil.which("xdotool"):
        try:
            pid_out = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowpid"],
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            pid = pid_out.stdout.strip()
            if pid.isdigit():
                comm_path = f"/proc/{pid}/comm"
                if os.path.exists(comm_path):
                    with open(comm_path, encoding="utf-8", errors="ignore") as fh:
                        app_name = fh.read().strip()
        except Exception:
            pass
    is_term = app_name.lower() in TERMINAL_EXECUTABLES
    if not is_term and len(app_name) >= 4:
        # /proc/<pid>/comm truncates to 15 chars: "gnome-terminal-server" arrives as
        # "gnome-terminal-", so match the truncated name against known terminals too.
        comm = app_name.lower()
        is_term = any(term.startswith(comm) for term in TERMINAL_EXECUTABLES)
    can_paste = bool(app_name and app_name.lower() not in {"cadence", "python3", "python"})
    return FocusInfo(
        can_paste=can_paste,
        is_terminal=is_term,
        app_name=app_name or "Linux",
        control_type="Terminal" if is_term else "LinuxApp",
        reason="Active Linux window" if can_paste else "No external window focused",
    )


def inspect_focused_window() -> FocusInfo:
    """Inspect the currently focused window across Windows, macOS, and Linux."""
    if sys.platform == "darwin":
        return _inspect_macos_window()
    if sys.platform.startswith("linux"):
        return _inspect_linux_window()
    if os.name != "nt":
        return FocusInfo(can_paste=False, is_terminal=False, app_name="Unknown", control_type="", reason="Unsupported OS")

    app_name = _get_foreground_process_name()
    caret_detected = _has_active_caret()
    exe = app_name.lower()
    if exe in TERMINAL_EXECUTABLES:
        return classify_focus_target(app_name, "Terminal", True, caret_detected)

    try:
        import uiautomation as auto

        with auto.UIAutomationInitializerInThread():
            ctrl = auto.GetFocusedControl()
            if ctrl is None:
                return classify_focus_target(app_name, "", False, caret_detected)
            ctype = str(ctrl.ControlTypeName or "")
            name_lower = str(ctrl.Name or "").lower()
            has_keyboard_focus = bool(getattr(ctrl, "HasKeyboardFocus", False))

            browser_decision = classify_browser_focus(
                app_name,
                ctype,
                name_lower,
                has_keyboard_focus=has_keyboard_focus,
                caret_detected=caret_detected,
            )
            if browser_decision is not None:
                return browser_decision

            has_text = _has_editable_pattern(ctrl)
            keyboard_focus = bool(
                getattr(ctrl, "IsKeyboardFocusable", False) or has_keyboard_focus
            )
            if exe in CHAT_APPS and keyboard_focus and ctype not in {
                "TabItemControl", "ToolBarControl", "WindowControl", "ButtonControl"
            }:
                has_text = True
            if exe == "notepad.exe" and ctype not in {"MenuItemControl", "ToolBarControl", "ButtonControl"}:
                has_text = True
            return classify_focus_target(app_name, ctype, has_text or caret_detected, caret_detected)
    except Exception:
        return classify_focus_target(app_name, "", caret_detected, caret_detected)


def _has_editable_pattern(ctrl) -> bool:  # pragma: no cover - Windows UIA
    try:
        val_pat = ctrl.GetValuePattern()
        if val_pat is not None and not getattr(val_pat, "IsReadOnly", False):
            return True
    except Exception:
        pass
    try:
        for getter in ("GetTextPattern", "GetTextEditPattern"):
            method = getattr(ctrl, getter, None)
            if method is not None and method() is not None and getattr(ctrl, "IsKeyboardFocusable", False):
                return True
    except Exception:
        pass
    return False


def _has_active_caret() -> bool:  # pragma: no cover - Windows Win32
    try:
        user32 = ctypes.windll.user32
        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
        class GUITHREADINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("flags", ctypes.c_uint), ("hwndActive", ctypes.c_void_p), ("hwndFocus", ctypes.c_void_p), ("hwndCapture", ctypes.c_void_p), ("hwndMenuOwner", ctypes.c_void_p), ("hwndMoveSize", ctypes.c_void_p), ("hwndCaret", ctypes.c_void_p), ("rcCaret", RECT)]
        hwnd = user32.GetForegroundWindow()
        tid = user32.GetWindowThreadProcessId(hwnd, None)
        info = GUITHREADINFO(ctypes.sizeof(GUITHREADINFO))
        return bool(tid and user32.GetGUIThreadInfo(tid, ctypes.byref(info)) and (info.flags & 1 or info.rcCaret.right != info.rcCaret.left or info.rcCaret.bottom != info.rcCaret.top))
    except Exception:
        return False


def _get_foreground_process_name() -> str:  # pragma: no cover - Windows Win32
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(260)
            size = ctypes.c_ulong(260)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return os.path.basename(buf.value)
            if psapi.GetModuleBaseNameW(handle, None, buf, 260):
                return buf.value
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return ""


def copy_to_clipboard(text: str) -> None:
    if pyperclip is not None:
        try:
            pyperclip.copy(text)
            return
        except Exception:
            pass
    if sys.platform == "darwin" and shutil.which("pbcopy"):
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)
    elif sys.platform.startswith("linux"):
        if shutil.which("xclip"):
            subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=False)
        elif shutil.which("xsel"):
            subprocess.run(["xsel", "--clipboard", "--input"], input=text.encode("utf-8"), check=False)
        elif shutil.which("wl-copy"):
            subprocess.run(["wl-copy"], input=text.encode("utf-8"), check=False)


def paste_text_if_focused(text: str, *, restore_clipboard: bool = True, started_focus: FocusInfo | None = None) -> FocusInfo:
    info = inspect_focused_window()
    if started_focus and started_focus.can_paste and not info.can_paste and started_focus.app_name.lower() == info.app_name.lower():
        info = started_focus
    get_cadence_logger(__name__).info(
        "paste attempt app=%s control=%s caret_detected=%s can_paste=%s",
        info.app_name, info.control_type, info.caret_detected, info.can_paste,
    )
    if not info.can_paste or not text:
        return info

    previous_clip: str | None = None
    if restore_clipboard and pyperclip is not None:
        try:
            previous_clip = pyperclip.paste()
        except Exception:
            previous_clip = None

    copy_to_clipboard(text)
    if pyperclip is not None:
        try:
            if pyperclip.paste() != text:
                get_cadence_logger(__name__).warning("clipboard verification failed")
        except Exception:
            pass
    time.sleep(0.05)
    _send_paste_keys(is_terminal=info.is_terminal)

    if restore_clipboard and previous_clip is not None and pyperclip is not None:
        time.sleep(0.2)
        try:
            pyperclip.copy(previous_clip)
        except Exception:
            pass
    return info


# ---- Win32 SendInput structures (64-bit Windows: sizeof(INPUT) == 40) ----
class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", _INPUT_UNION),
    ]


if os.name == "nt":
    assert ctypes.sizeof(INPUT) == 40, f"INPUT size is {ctypes.sizeof(INPUT)} bytes, expected 40"


def _send_paste_keys(*, is_terminal: bool) -> None:  # pragma: no cover - OS native
    if sys.platform == "darwin":
        try:
            subprocess.run(
                ["osascript", "-e", 'tell application "System Events" to keystroke "v" using command down'],
                check=False,
                timeout=2.0,
            )
        except Exception:
            pass
        return

    if sys.platform.startswith("linux"):
        combo = "ctrl+shift+v" if is_terminal else "ctrl+v"
        if shutil.which("xdotool"):
            subprocess.run(["xdotool", "key", "--clearmodifiers", combo], check=False, timeout=2.0)
        elif shutil.which("wtype"):
            if is_terminal:
                subprocess.run(["wtype", "-M", "ctrl", "-M", "shift", "-k", "v", "-m", "shift", "-m", "ctrl"], check=False)
            else:
                subprocess.run(["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"], check=False)
        return

    if os.name != "nt":
        return

    user32 = ctypes.windll.user32
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002

    VK_CONTROL = 0x11
    VK_LCONTROL = 0xA2
    VK_RCONTROL = 0xA3
    VK_SHIFT = 0x10
    VK_LSHIFT = 0xA0
    VK_RSHIFT = 0xA1
    VK_MENU = 0x12
    VK_LMENU = 0xA4
    VK_RMENU = 0xA5
    VK_LWIN = 0x5B
    VK_RWIN = 0x5C
    VK_V = 0x56

    def _is_key_down(vk: int) -> bool:
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    def _make_key_event(vk: int, flags: int = 0) -> INPUT:
        scan = user32.MapVirtualKeyW(vk, 0)
        ki = _KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=None)
        return INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=ki))

    modifier_keys = (
        VK_MENU, VK_LMENU, VK_RMENU,
        VK_CONTROL, VK_LCONTROL, VK_RCONTROL,
        VK_SHIFT, VK_LSHIFT, VK_RSHIFT,
        VK_LWIN, VK_RWIN,
    )
    release_events = []
    alt_was_down = False
    for vk in modifier_keys:
        if _is_key_down(vk):
            if vk in (VK_MENU, VK_LMENU, VK_RMENU):
                alt_was_down = True
            release_events.append(_make_key_event(vk, KEYEVENTF_KEYUP))

    hwnd_before = user32.GetForegroundWindow()
    events = list(release_events)
    events.append(_make_key_event(VK_CONTROL))
    if is_terminal:
        events.append(_make_key_event(VK_SHIFT))
    events.append(_make_key_event(VK_V))
    time.sleep(0.015)
    events.append(_make_key_event(VK_V, KEYEVENTF_KEYUP))
    if is_terminal:
        events.append(_make_key_event(VK_SHIFT, KEYEVENTF_KEYUP))
    events.append(_make_key_event(VK_CONTROL, KEYEVENTF_KEYUP))

    arr = (INPUT * len(events))(*events)
    sent = user32.SendInput(len(events), ctypes.byref(arr), ctypes.sizeof(INPUT))
    err = ctypes.get_last_error()
    hwnd_after = user32.GetForegroundWindow()

    get_cadence_logger(__name__).info(
        "send_input_sent=%d expected=%d err=%d hwnd_before=%d hwnd_after=%d alt_was_down=%s",
        sent, len(events), err, hwnd_before, hwnd_after, alt_was_down,
    )
