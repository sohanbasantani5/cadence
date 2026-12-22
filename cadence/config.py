"""Configuration, data paths, defaults, and the active Cadence theme (package: cadence)."""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum


def get_app_data_dir() -> Path:
    r"""Return %APPDATA%\Cadence on Windows, ~/Library/Application Support/Cadence on macOS, or ~/.local/share/Cadence on Linux."""
    import sys
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    app_dir = base / "Cadence"
    app_dir.mkdir(parents=True, exist_ok=True)
    return app_dir


def get_audio_cache_dir() -> Path:
    audio_dir = get_app_data_dir() / "audio_cache"
    audio_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir


def get_models_dir() -> Path:
    models_dir = get_app_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_db_path() -> Path:
    return get_app_data_dir() / "cadence.db"


def get_meetings_dir() -> Path:
    """Local meeting recordings: %APPDATA%\\Cadence\\meetings\\<meeting_id>\\ (100% local)."""
    meetings = get_app_data_dir() / "meetings"
    meetings.mkdir(parents=True, exist_ok=True)
    return meetings


def get_cadence_logger(name: str) -> logging.Logger:
    root = logging.getLogger("cadence")
    if not root.handlers:
        handler = logging.FileHandler(get_app_data_dir() / "cadence.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    # Child loggers must not double-log through the root handler
    logger = logging.getLogger(name)
    logger.propagate = True
    return logger


DEFAULT_SETTINGS: dict[str, str] = {
    # Retention (hours) — 48 hours = 2 days so late-night work survives till morning
    "retention_hours": "48",
    # Shortcuts: no Alt (menu bars blur the chat box) and no Win (Start menu / virtual-desktop
    # shortcuts) and nothing Chrome or Windows already binds.
    "hotkey_hold": "ctrl+shift+space",
    "hotkey_toggle": "ctrl+2",
    "hotkey_cancel": "esc",
    "hotkey_copy_last": "ctrl+shift+f9",
    "hotkey_open_app": "ctrl+shift+f10",
    # ASR Engine: auto (Groq Whisper first when a Groq key exists, local Parakeet fallback)
    # | parakeet_onnx (local only, offline) | parakeet_http | cloud_openai (legacy = auto)
    "asr_provider": "auto",
    "parakeet_model_name": "nemo-parakeet-tdt-0.6b-v3",
    "parakeet_model_dir": "",
    "parakeet_http_url": "http://127.0.0.1:8000/v1/audio/transcriptions",
    "asr_cloud_url": "https://api.groq.com/openai/v1/audio/transcriptions",
    "asr_cloud_model": "whisper-large-v3",  # best on slow speech / Hinglish; turbo = lowest latency
    "asr_language": "auto",  # auto omits language; en; hi
    "asr_cloud_api_key": "",
    # Which of the 3 local English models is active
    "asr_model_id": "parakeet_v3",
    # Cleanup: instant deterministic Light by default; the LLM is strictly opt-in.
    # "none" = raw transcript, "light" = <5 ms local rules, "medium" = opt-in LLM reword.
    "cleanup_level": "light",
    "enable_llm_cleanup": "true",
    # Fast LLM Cleanup + Auto-Dictionary (OpenAI-compatible endpoint)
    "llm_enabled": "true",
    "llm_base_url": "https://api.groq.com/openai/v1",
    "llm_model": "openai/gpt-oss-120b",
    "llm_api_key": "",
    "auto_learn_dictionary": "true",
    "ask_before_saving_words": "true",  # confirm each new word before it enters the dictionary
    # Cleanup fallback chain: Groq (llm_*) -> OpenRouter -> Gemini on 429/5xx/timeout
    "nvidia_api_key": "",
    "nvidia_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "openrouter_api_key": "",
    "openrouter_model": "openrouter/free",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    # Audio & Behavior — empty index + Auto-Follow name = Windows default input, resolved per recording
    "audio_device_index": "",
    "audio_device_name": "System Default (Auto-Follow)",
    "sample_rate": "16000",
    "paste_restore_clipboard": "true",
    "launch_at_startup": "true",  # ON by default per spec
    # UI & Experience
    "theme": "warm_cream",  # "warm_cream" (default) or "warm_espresso"
    "ui_design": "refined",  # "refined" (brand-indigo layout) or "classic" (the original look)
    "sound_cues": "true",  # ON by default per spec
    "pill_position": "",  # "x,y" offset of the dragged pill from the primary screen's top-left; "" = bottom-center
    "pill_mode": "dynamic",  # "dynamic" (Wave Only) or "live_preview" (Wave + Live Preview)
    "user_name": "",  # Display name for welcome greeting (empty = first run)
    # First-run onboarding
    "onboarding_complete": "false",
    "welcome_banner_dismissed": "false",
}


class ThemeMode(Enum):
    WARM_CREAM = "warm_cream"
    WARM_ESPRESSO = "warm_espresso"


@dataclass(frozen=True)
class ThemeTokens:
    """Warm Cream (default light) & Warm Espresso (optional dark) — matte, flat, zero gradients."""

    # Warm Cream (Default Light) - Exact spec from requirements
    canvas: str = "#FCFBF8"
    sheet: str = "#FCFBF8"
    rail: str = "#F5F2EB"
    surface: str = "#FFFFFF"
    surface_hover: str = "#F3EFE6"
    surface_active: str = "#EAE4D8"
    border: str = "#E6E0D4"
    border_strong: str = "#DCD5C8"

    text_primary: str = "#1C1A17"
    text_secondary: str = "#6E6A63"
    text_muted: str = "#9C968C"

    accent: str = "#24221F"
    accent_hover: str = "#383530"
    accent_subtle: str = "rgba(36, 34, 31, 0.08)"
    accent_text: str = "#FAF8F4"

    recording: str = "#C84B4B"
    recording_subtle: str = "rgba(200, 75, 75, 0.12)"
    success: str = "#2E7D4F"
    success_subtle: str = "rgba(46, 125, 79, 0.12)"
    warning: str = "#B98A3C"
    warning_subtle: str = "rgba(185, 138, 60, 0.12)"

    font_ui: str = '"Cabinet Grotesk", "Plus Jakarta Sans", "Inter", "Segoe UI", sans-serif'
    font_display: str = '"Cabinet Grotesk", "Plus Jakarta Sans", "Inter", "Segoe UI", sans-serif'
    font_body: str = '"Plus Jakarta Sans", "Cabinet Grotesk", "Inter", "Segoe UI", sans-serif'
    font_mono: str = '"JetBrains Mono", "Cascadia Mono", "Consolas", monospace'

    # Warm Espresso (Dark Toggle) - Clean, high-contrast, NO muddy brown
    @property
    def espresso(self) -> "ThemeTokens":
        return ThemeTokens(
            # Clean neutral-charcoal dark — zero muddy brown
            canvas="#111113",
            sheet="#17171A",
            rail="#111113",
            surface="#1E1E22",
            surface_hover="#26262B",
            surface_active="#2E2E34",
            border="#2A2A30",
            border_strong="#34343C",
            text_primary="#F4F4F5",
            text_secondary="#A1A1AA",
            text_muted="#71717A",
            accent="#D9AD62",
            accent_hover="#E5BD7A",
            accent_subtle="rgba(217, 173, 98, 0.12)",
            accent_text="#111113",
            recording="#D14343",
            recording_subtle="rgba(209, 67, 67, 0.14)",
            success="#2E8B5B",
            success_subtle="rgba(46, 139, 91, 0.14)",
            warning="#D9AD62",
            warning_subtle="rgba(217, 173, 98, 0.12)",
            font_ui=self.font_ui,
            font_display=self.font_display,
            font_body=self.font_body,
            font_mono=self.font_mono,
        )


CREAM = ThemeTokens()
ESPRESSO = CREAM.espresso


class _ActiveTheme:
    """Live theme holder. Attribute reads (THEME.text_primary, ...) always reflect the active mode."""

    def __init__(self) -> None:
        self._mode: ThemeMode = ThemeMode.WARM_CREAM

    @property
    def mode(self) -> ThemeMode:
        return self._mode

    @property
    def espresso(self) -> ThemeTokens:
        return ESPRESSO

    @property
    def warm_cream(self) -> ThemeTokens:
        return CREAM

    @property
    def _tokens(self) -> ThemeTokens:
        return ESPRESSO if self._mode == ThemeMode.WARM_ESPRESSO else CREAM

    def __getattr__(self, name: str):
        # Called only for attributes not found above (e.g. text_primary, rail, surface...)
        return getattr(self._tokens, name)


def set_theme_mode(mode: ThemeMode) -> None:
    """Switch the active theme globally. All THEME.* reads follow immediately."""
    THEME._mode = mode


# Default to Warm Cream
THEME = _ActiveTheme()

# Exact family name reported by QFontDatabase after Satoshi is registered.
# theme.py / pill.py read this at runtime so QSS always matches the loaded font.
UI_FONT_FAMILY = "Satoshi"


def set_ui_font_family(name: str) -> None:
    """Store the exact family name returned by ``QFontDatabase.applicationFontFamilies``."""
    global UI_FONT_FAMILY
    UI_FONT_FAMILY = name.strip() or "Satoshi"


def ui_font_family() -> str:
    return UI_FONT_FAMILY