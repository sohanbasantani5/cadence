"""Cadence desktop application entrypoint (`python -m cadence` or `pythonw -m cadence`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtNetwork import QLocalServer, QLocalSocket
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
from cadence.ui.pill import FloatingPill, WordSuggestionCard
from cadence.ui.theme import apply_tooltip_palette, build_stylesheet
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
    word_suggestions = Signal(list)
    preview_text = Signal(str, bool)
    engine_changed = Signal(str)


class SingleInstanceGuard:
    """Keep exactly one Cadence process alive.

    A Win32 named mutex handles the process-level race; QLocalServer/QLocalSocket
    carries the "SHOW" request from a secondary launch back to the primary
    instance so a tray-hidden window is restored instead of duplicated.
    """

    SERVER_NAME = "cadence_single_instance_v1"
    MUTEX_NAME = "Local\\CadenceSingleInstanceMutex"
    SHOW_MESSAGE = "SHOW"

    def __init__(
        self,
        on_show: Callable[[], None] | None = None,
        *,
        server_name: str | None = None,
        use_mutex: bool = True,
    ) -> None:
        self.on_show = on_show
        self.server_name = server_name or self.SERVER_NAME
        self.use_mutex = use_mutex
        self._server: QLocalServer | None = None
        self._mutex_handle = None

    def _acquire_mutex(self) -> bool:
        """True only for the first process holding the Win32 mutex."""
        if not self.use_mutex or sys.platform != "win32":
            return True
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
            kernel32.CreateMutexW.restype = ctypes.c_void_p
            handle = kernel32.CreateMutexW(None, False, self.MUTEX_NAME)
            if not handle:
                return False
            self._mutex_handle = handle  # keep it alive for the process lifetime
            ERROR_ALREADY_EXISTS = 183
            return kernel32.GetLastError() != ERROR_ALREADY_EXISTS
        except Exception:
            # Never block startup because of a mutex/platform quirk.
            return True

    def try_acquire(self) -> bool:
        """Claim primary status; returns False for a secondary launch."""
        if not self._acquire_mutex():
            return False

        # Probe first so a live server is never removed by a second instance.
        probe = QLocalSocket()
        probe.connectToServer(self.server_name)
        if probe.waitForConnected(250):
            probe.disconnectFromServer()
            return False

        # Dead socket/pipe left by a crash — clear it, then listen.
        QLocalServer.removeServer(self.server_name)
        server = QLocalServer()
        if not server.listen(self.server_name):
            return False
        server.newConnection.connect(self._on_new_connection)
        self._server = server
        get_cadence_logger("cadence.main").info(
            "single-instance server listening: %s", self.server_name
        )
        return True

    def notify_primary(self) -> bool:
        """Ask the running instance to show its window; used by secondary launches."""
        socket = QLocalSocket()
        socket.connectToServer(self.server_name)
        if not socket.waitForConnected(1000):
            return False
        socket.write(self.SHOW_MESSAGE.encode("utf-8"))
        socket.flush()
        # A secondary process has no running event loop yet — pump once so the
        # queued bytes are actually handed to the named pipe.
        QCoreApplication.processEvents()
        socket.waitForBytesWritten(1000)
        QCoreApplication.processEvents()
        socket.disconnectFromServer()
        return True

    def _on_new_connection(self) -> None:
        server = self._server
        if server is None:
            return
        while server.hasPendingConnections():
            connection = server.nextPendingConnection()
            if connection is None:
                continue
            connection.readyRead.connect(lambda c=connection: self._read_request(c))
            connection.disconnected.connect(connection.deleteLater)
            # A fast sender may have written before readyRead was attached.
            self._read_request(connection)

    def _read_request(self, connection: QLocalSocket) -> None:
        data = connection.readAll()
        if data.isEmpty():
            # Data may still be in flight — let readyRead deliver it.
            return
        try:
            message = bytes(data).decode("utf-8", "ignore").strip()
        except Exception:
            message = ""
        if message == self.SHOW_MESSAGE and self.on_show is not None:
            self.on_show()
        connection.disconnectFromServer()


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
    # Must run before anything imports onnxruntime: routes it to the optional GPU pack if installed.
    from cadence.core import gpu
    gpu.enable()

    app = QApplication(sys.argv)
    app.setApplicationName("Cadence")
    app.setOrganizationName("Cadence")
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(create_cadence_icon())

    # Linux (Mint/Ubuntu) gets the Fusion style so buttons, scrollbars and the pill
    # toggles render identically to the Windows build instead of the GTK-ish default.
    is_linux = sys.platform.startswith("linux")
    if is_linux:
        app.setStyle("Fusion")

    # Register fonts AFTER QApplication is created, then set the exact family as
    # the application-wide default (heads, labels, buttons, transcripts).
    satoshi_family = _register_fonts()
    if is_linux:
        # Satoshi ships with the app; Inter / Sans Serif cover any glyph it lacks.
        ui_font = QFont()
        ui_font.setFamilies(["Satoshi", "Inter", "Sans Serif"])
        ui_font.setPointSize(10)
        app.setFont(ui_font)
    else:
        app.setFont(QFont(satoshi_family, 10))
    get_cadence_logger("cadence.main").info("UI font family: %s", satoshi_family)

    # --- Single-instance guard ---------------------------------------------
    # Runs before any window, tray icon, database access or model warmup. A
    # secondary launch only asks the primary instance to show its window.
    guard = SingleInstanceGuard()
    if not guard.try_acquire():
        if not guard.notify_primary():
            get_cadence_logger("cadence.main").warning(
                "could not reach the running Cadence instance"
            )
        return 0
    app._single_instance_guard = guard  # keep server + mutex alive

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
    app.setStyleSheet(build_stylesheet(theme_mode, settings.get("ui_design", "refined")))
    apply_tooltip_palette(theme_mode)

    bridge = UiBridge()
    pill = FloatingPill()
    pill.set_pill_mode(settings.get("pill_mode", "dynamic"))
    _saved = settings.get("pill_position", "")
    if _saved.strip().lower() in ("bottom", "top", "left", "right"):
        pill.move_to_edge(_saved.strip().lower())
    elif _saved:
        try:
            _x, _y = (int(v) for v in _saved.split(","))
            pill.set_saved_offset((_x, _y))
        except ValueError:
            pass
    pill.position_dragged.connect(lambda off: db.set_setting("pill_position", f"{off[0]},{off[1]}"))
    pill.edge_selected.connect(lambda edge: db.set_setting("pill_position", edge))

    # --- Window first (kept hidden until onboarding settles) ----------------
    window = MainWindow(
        db,
        on_retry=lambda entry_id: None,  # wired below once the controller exists
        on_history_changed=bridge.history_changed.emit,
        on_dictionary_changed=bridge.dictionary_changed.emit,
        on_open_window=lambda: (window.show(), window.raise_(), window.activateWindow()),
    )

    def bring_to_front() -> None:
        """Restore the main window from the tray/taskbar and focus it."""
        window.showNormal()
        window.show()
        window.raise_()
        window.activateWindow()

    guard.on_show = bring_to_front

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
    bridge.preview_text.connect(pill.set_preview_text, Qt.ConnectionType.QueuedConnection)
    bridge.engine_changed.connect(window.update_engine_status, Qt.ConnectionType.QueuedConnection)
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
        on_word_suggestions=bridge.word_suggestions.emit,
        on_preview_text=lambda text, hint=False: bridge.preview_text.emit(text, hint),
        on_engine_changed=bridge.engine_changed.emit,
        on_pill_reset=pill.reset_position,
        on_pill_edge=pill.move_to_edge,
    )

    pill.cancel_clicked.connect(controller.cancel_recording)
    pill.finish_clicked.connect(controller.stop_and_process)
    pill.undo_clicked.connect(controller.undo_cancel)

    # --- Ask-before-saving new words (bottom-right, non-activating) ----------
    word_card = WordSuggestionCard(is_busy=lambda: controller.recorder.is_recording)
    word_card.accepted.connect(controller.accept_word)
    word_card.skipped.connect(controller.skip_word)
    bridge.word_suggestions.connect(word_card.enqueue, Qt.ConnectionType.QueuedConnection)
    window.theme_changed.connect(lambda mode: word_card.update())
    app._cadence_word_card = word_card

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
        # The stylesheet, icons and viewers were already themed above and in MainWindow(); applying the
        # whole theme again here cost about 3 s of start-up for no visible change.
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