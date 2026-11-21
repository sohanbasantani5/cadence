"""Windows startup registry helper for Cadence — manages HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run.

Cadence launches windowless via ``pythonw.exe -m cadence`` (or ``Cadence.exe`` when
frozen/built) — never a ``.bat`` or PowerShell console window — so login startup is
100% silent and lands in the system tray.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_NAME = "Cadence"


def build_run_command() -> str:
    """Pure helper: the silent windowless command used to launch Cadence at startup.

    Frozen builds register ``Cadence.exe`` itself (no interpreter, no console).
    Development installs register ``pythonw.exe -m cadence``. Neither path
    involves a ``.bat`` file or PowerShell, so Launch at Login is fully silent.
    """
    if getattr(sys, "frozen", False):
        # PyInstaller one-folder build: dist\Cadence\Cadence.exe
        return f'"{Path(sys.executable).resolve()}"'

    # Dev mode: .venv\Scripts\pythonw.exe next to the running interpreter
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        candidate = Path(sys.executable).parent.parent / ".venv" / "Scripts" / "pythonw.exe"
        if candidate.exists():
            pythonw = candidate
    return f'"{pythonw}" -m cadence'


def _get_run_command() -> str:
    """Get the command to run Cadence at startup (windowless, no .bat/PowerShell)."""
    return build_run_command()


def is_startup_enabled() -> bool:
    """Check if Cadence is registered to run at startup."""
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
    """Enable or disable Cadence startup registration."""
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
                    pass  # Already not registered
        return True
    except Exception as e:
        print(f"Failed to {'enable' if enabled else 'disable'} startup: {e}")
        return False


def get_startup_command() -> str:
    """Get the current startup command (for verification)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, APP_NAME)
            return str(value)
    except Exception:
        return ""


if __name__ == "__main__":
    # Quick test
    print(f"Startup enabled: {is_startup_enabled()}")
    print(f"Command: {get_startup_command()}")
