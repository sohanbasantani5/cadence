"""Cadence desktop application entrypoint (`python -m cadence` or `pythonw -m cadence`)."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QDialog, QVBoxLayout, QLabel, QPushButton

from cadence.config import (
    DEFAULT_SETTINGS,
    get_cadence_logger,
    THEME,
    ThemeMode,
    set_theme_mode,
    set_ui_font_family,
)
from cadence.core.controller import CadenceController
from cadence.core.database import Database
from cadence.core.models import MODEL_REGISTRY, check_local_model_files, default_model
from cadence.core.startup_registry import set_startup_enabled
from cadence.ui.main_window import MainWindow
from cadence.ui.onboarding import OnboardingWizard, can_continue, onboarding_required
from cadence.ui.pill import FloatingPill
from cadence.ui.theme import build_stylesheet
from cadence.ui.tray import CadenceTray, create_cadence_icon


class UiBridge(QObject):
    """Marshals background engine callbacks safely onto the Qt main UI thread."""

    pill_state = Signal(str, str, str)
    audio_levels = Signal(list)
    history_changed = Signal()
    dictionary_changed = Signal()
    open_window = Signal()
    engine_ready = Signal()
    toast = Signal(str)


def _is_valid_font_binary(path: Path) -> bool:
    """Reject HTML/error pages accidentally saved with a font extension."""
    try:
        data = path.read_bytes()[:4]
    except OSError:
        return False
    return len(data) == 4 and data in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")


def _register_fonts() -> str:
    """Register bundled fonts; return the exact loaded Satoshi family name.

    Must be called AFTER QApplication is created. QFontDatabase reports the
    real internal family name (which can differ from the file name), so we
    read it back and store it for QSS and the QApplication default font.
    """
    fonts_dir = Path(__file__).parent / "assets" / "fonts"
    font_files = [
        # Global UI + display face
        "Satoshi-Regular.ttf",
        "Satoshi-Medium.ttf",
        "Satoshi-Bold.ttf",
        "Satoshi-Black.ttf",
        # Kept registered for legacy settings / fallbacks
        "CabinetGrotesk-Regular.ttf",
        "CabinetGrotesk-Medium.ttf",
        "CabinetGrotesk-Bold.ttf",
        "CabinetGrotesk-Extrabold.ttf",
        "PlusJakartaSans-Variable.ttf",
        "PlusJakartaSans-Italic-Variable.ttf",
        "Lora-Variable.ttf",
        "Lora-Italic-Variable.ttf",
        # Timestamps / keycaps only
        "JetBrainsMono-Regular.ttf",
        "JetBrainsMono-Medium.ttf",
        "JetBrainsMono-SemiBold.ttf",
        "JetBrainsMono-Bold.ttf",
    ]

    satoshi_family = "Satoshi"
    for font_file in font_files:
        font_path = fonts_dir / font_file
        if not font_path.exists():
            continue
        if not _is_valid_font_binary(font_path):
            print(f"Warning: not a valid font binary: {font_path}")
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_file.startswith("Satoshi-Regular") and font_id >= 0:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                satoshi_family = families[0]
    set_ui_font_family(satoshi_family)
    return satoshi_family


def _active_model_ready(db: Database) -> bool:
    settings = db.get_all_settings()
    active_id = settings.get("asr_model_id") or default_model().id
    spec = MODEL_REGISTRY.get(active_id) or default_model()
    candidate_dirs = [spec.model_dir()]
    pm_dir = settings.get("parakeet_model_dir", "").strip()
    if pm_dir:
        candidate_dirs.append(Path(pm_dir))
    found, _ = check_local_model_files(spec, candidate_dirs)
    return found


def main() -> int:
    from cadence.config import get_cadence_logger
    get_cadence_logger("cadence")

    app = QApplication(sys.argv)
    app.setApplicationName("Cadence")
    app.setOrganizationName("Cadence")
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(create_cadence_icon())

    # Register fonts AFTER QApplication is created, then set the exact family as
    # the application-wide default (heads, labels, buttons, transcripts).
    satoshi_family = _register_fonts()
    app.setFont(QFont(satoshi_family, 10))
    get_cadence_logger("cadence.main").info("UI font family: %s", satoshi_family)

    db = Database()
    settings = db.get_all_settings()

    # Theme from settings (default to Warm Cream)
    theme_str = settings.get("theme", "warm_cream")
    if theme_str == "obsidian":
        theme_str = "warm_espresso"
    elif theme_str == "ivory":
        theme_str = "warm_cream"
    theme_mode = ThemeMode(theme_str)
    set_theme_mode(theme_mode)
    app.setStyleSheet(build_stylesheet(theme_mode))

    bridge = UiBridge()
    pill = FloatingPill()
    pill.set_pill_mode(settings.get("pill_mode", "dynamic"))

    # --- Window first (kept hidden until onboarding settles) ----------------
    window = MainWindow(
        db,
        on_retry=lambda entry_id: None,  # wired below once the controller exists
        on_history_changed=bridge.history_changed.emit,
        on_dictionary_changed=bridge.dictionary_changed.emit,
        on_open_window=lambda: (window.show(), window.raise_(), window.activateWindow()),
    )

    def bring_to_front() -> None:
        window.show()
        window.raise_()
        window.activateWindow()

    # --- Thread marshalling -------------------------------------------------
    # Every engine callback originates on a hotkey / audio / worker thread.
    # Route them through the bridge with QueuedConnection so the pill and the
    # window are only ever touched on the Qt main thread. Keep strong refs.
    bridge.pill_state.connect(pill.set_pill_state, Qt.ConnectionType.QueuedConnection)
    bridge.audio_levels.connect(pill.set_levels, Qt.ConnectionType.QueuedConnection)
    bridge.history_changed.connect(window.refresh_history, Qt.ConnectionType.QueuedConnection)
    bridge.dictionary_changed.connect(window.refresh_dictionary, Qt.ConnectionType.QueuedConnection)
    bridge.open_window.connect(bring_to_front, Qt.ConnectionType.QueuedConnection)
    bridge.engine_ready.connect(window.update_engine_status, Qt.ConnectionType.QueuedConnection)
    bridge.toast.connect(window.show_toast, Qt.ConnectionType.QueuedConnection)
    app._cadence_pill = pill          # keep the pill alive for the app lifetime
    app._cadence_bridge = bridge      # keep signal connections alive

    def quit_app() -> None:
        controller.stop()
        tray.hide()
        app.quit()

    def on_theme_changed(new_mode: ThemeMode) -> None:
        window.apply_theme(new_mode)
        pill.update()  # Repaint pill with new theme

    def on_user_name_changed(name: str) -> None:
        window.update_greeting(name)

    # --- Controller ---------------------------------------------------------
    def controller_on_pill_state(state: str, title: str, subtitle: str) -> None:
        # May be called from a hotkey/worker thread — emit only; the queued
        # connection hops to the GUI thread before touching the pill.
        bridge.pill_state.emit(state, title, subtitle)

    def controller_on_audio_levels(levels: list[float]) -> None:
        bridge.audio_levels.emit(levels)

    def controller_on_history_changed() -> None:
        bridge.history_changed.emit()

    def controller_on_dictionary_changed() -> None:
        bridge.dictionary_changed.emit()

    controller = CadenceController(
        db,
        on_pill_state=controller_on_pill_state,
        on_audio_levels=controller_on_audio_levels,
        on_history_changed=controller_on_history_changed,
        on_dictionary_changed=controller_on_dictionary_changed,
        on_open_window=bridge.open_window.emit,
        on_pill_mode_changed=lambda mode: pill.set_pill_mode(mode),
        on_sound_cues_changed=lambda enabled: None,
        on_engine_ready=bridge.engine_ready.emit,
        on_toast=bridge.toast.emit,
    )

    window._bind_controller(controller)
    window.engine_ready.connect(
        lambda: controller.warmup_engine(force=True), Qt.ConnectionType.QueuedConnection
    )
    window.theme_changed.connect(lambda mode: pill.update())
    controller.start()

    # --- Tray ---------------------------------------------------------------
    tray = CadenceTray(
        on_open=bring_to_front,
        on_toggle_record=controller.toggle_recording,
        on_copy_last=controller.copy_last_transcription,
        on_quit=quit_app,
    )
    tray.show()

    # --- First-run onboarding ----------------------------------------------
    def finish_onboarding() -> None:
        window.update_theme(theme_mode)
        window.refresh_history()
        if settings.get("welcome_banner_dismissed", "false").lower() != "true":
            window.show_welcome_banner()
        window.show()

    # Check if already configured: user_name, local Parakeet v3 model, and llm_api_key all present
    already_configured = (
        settings.get("user_name", "").strip() and
        _active_model_ready(db) and
        settings.get("llm_api_key", "").strip()
    )

    required = onboarding_required(db.get_all_settings(), _active_model_ready(db))
    
    if already_configured:
        # Auto-mark onboarding complete and skip wizard
        if db.get_all_settings().get("onboarding_complete", "false").lower() != "true":
            db.set_setting("onboarding_complete", "true")
        finish_onboarding()
    elif required:
        wizard = OnboardingWizard(db, on_complete=finish_onboarding, parent=window)
        wizard.exec()
        # If the wizard was accepted, settings are already persisted
        if not window.isVisible():
            finish_onboarding()
    else:
        # Already-configured PC (fallback): mark onboarding complete and show the banner once
        if db.get_all_settings().get("onboarding_complete", "false").lower() != "true":
            db.set_setting("onboarding_complete", "true")
        if settings.get("welcome_banner_dismissed", "false").lower() != "true":
            window.show_welcome_banner()
        window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())