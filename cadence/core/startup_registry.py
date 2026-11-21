"""Cross-platform Launch at Login helper: Windows Registry, macOS LaunchAgents, Linux XDG Autostart."""

from __future__ import annotations

import os
import plistlib
import sys
from pathlib import Path

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_NAME = "Cadence"
MAC_PLIST_LABEL = "com.cadence.app"


def _mac_plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{MAC_PLIST_LABEL}.plist"


def _linux_autostart_path() -> Path:
    cfg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return cfg / "autostart" / "cadence.desktop"


def build_run_command() -> str:
    """Return the silent launch command for the active operating system."""
    if getattr(sys, "frozen", False):
        return f'"{Path(sys.executable).resolve()}"'

    if os.name == "nt":
        pythonw = Path(sys.executable).with_name("pythonw.exe")
        if not pythonw.exists():
            candidate = Path(sys.executable).parent.parent / ".venv" / "Scripts" / "pythonw.exe"
            if candidate.exists():
                pythonw = candidate
        return f'"{pythonw}" -m cadence'

    return f'"{Path(sys.executable).resolve()}" -m cadence'


def _get_run_command() -> str:
    return build_run_command()


def is_startup_enabled() -> bool:
    if sys.platform == "darwin":
        return _mac_plist_path().is_file()
    if sys.platform.startswith("linux"):
        return _linux_autostart_path().is_file()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            try:
                value, _ = winreg.QueryValueEx(key, APP_NAME)
                return bool(value)
            except FileNotFoundError:
                return False
    except Exception:
        return False


def set_startup_enabled(enabled: bool) -> bool:
    if sys.platform == "darwin":
        plist_path = _mac_plist_path()
        try:
            if enabled:
                plist_path.parent.mkdir(parents=True, exist_ok=True)
                prog_args = (
                    [str(Path(sys.executable).resolve())]
                    if getattr(sys, "frozen", False)
                    else [str(Path(sys.executable).resolve()), "-m", "cadence"]
                )
                payload = {
                    "Label": MAC_PLIST_LABEL,
                    "ProgramArguments": prog_args,
                    "RunAtLoad": True,
                    "KeepAlive": False,
                }
                with plist_path.open("wb") as fh:
                    plistlib.dump(payload, fh)
            elif plist_path.exists():
                plist_path.unlink()
            return True
        except Exception:
            return False

    if sys.platform.startswith("linux"):
        desktop_path = _linux_autostart_path()
        try:
            if enabled:
                desktop_path.parent.mkdir(parents=True, exist_ok=True)
                exec_cmd = build_run_command().replace('"', "")
                desktop_path.write_text(
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    "Name=Cadence\n"
                    "Comment=Local GPU/CPU Voice Dictation\n"
                    f"Exec={exec_cmd}\n"
                    "Icon=cadence\n"
                    "Terminal=false\n"
                    "X-GNOME-Autostart-enabled=true\n",
                    encoding="utf-8",
                )
            elif desktop_path.exists():
                desktop_path.unlink()
            return True
        except Exception:
            return False

    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_WRITE) as key:
            if enabled:
                cmd = _get_run_command()
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except Exception:
        return False


def get_startup_command() -> str:
    if sys.platform == "darwin":
        p = _mac_plist_path()
        return str(p) if p.is_file() else ""
    if sys.platform.startswith("linux"):
        p = _linux_autostart_path()
        return str(p) if p.is_file() else ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, APP_NAME)
            return str(value)
    except Exception:
        return ""
