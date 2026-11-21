"""Main Cadence window — Warm Cream shell with Home feed, Dictionary, Models, Shortcuts, Settings."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QThread, QObject, QTimer, Signal, QSize
from PySide6.QtGui import QColor, QFont, QCursor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from cadence.config import DEFAULT_SETTINGS, THEME, ThemeMode, set_theme_mode
from cadence.core.audio import AudioRecorder
from cadence.core.database import Database
from cadence.core.hardware import gpu_ready, readiness_label
from cadence.core.injector import copy_to_clipboard
from cadence.core.models import (
    MODEL_REGISTRY,
    ModelSpec,
    activate_model,
    check_local_model_files,
    default_model,
    delete_model,
    downloaded_models,
    download_model_with_progress,
    is_model_downloaded,
    link_local_files,
    list_models,
    local_search_dirs,
    verify_model_loads,
)
from cadence.core.startup_registry import is_startup_enabled, set_startup_enabled
from cadence.ui.icons import (
    IconName,
    _get_icon_pixmap,
    brand_logo,
    cadence_app_icon,
    cadence_logo_pixmap,
    clear_icon_cache,
    nav_icon,
    refresh_icon_widgets,
    theme_icon_ink,
)
from cadence.ui.onboarding import OnboardingWizard
from cadence.ui.theme import build_stylesheet
from cadence.ui.widgets import (
    HomeFeedCard,
    SmoothToggleSwitch,
    StatCard,
    DictionaryRow,
    format_number_compact,
)


# ----------------------------------------------------------------------
# Model download worker
# ----------------------------------------------------------------------


class ModelDownloadWorker(QObject):
    progress = Signal(int, int, float)  # bytes_downloaded, total_bytes, eta_seconds
    finished = Signal(bool, str)  # success, message
    status = Signal(str)

    def __init__(self, spec: ModelSpec, local_dirs: list[Path]) -> None:
        super().__init__()
        self._model = spec
        self._local_dirs = local_dirs
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation — checked between every chunk, aborts immediately."""
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        try:
            if self.is_cancelled():
                self.finished.emit(False, "Download cancelled.")
                return
            self.status.emit(f"Scanning local directories for {self._model.name}...")
            found, found_path = check_local_model_files(self._model, self._local_dirs)
            if found and found_path:
                self.status.emit(f"Found locally at {found_path}, linking...")
                self.finished.emit(True, f"Model linked from {found_path} (zero re-download).")
                return

            self.status.emit(f"Downloading {self._model.name} ({self._model.size_mb} MB)...")

            def progress_cb(downloaded: int, total: int, eta: float) -> None:
                if not self.is_cancelled():
                    self.progress.emit(downloaded, total, eta)

            success, msg = download_model_with_progress(
                self._model,
                progress_cb,
                self.is_cancelled,
            )
            if self.is_cancelled():
                self.finished.emit(False, "Download cancelled.")
                return
            self.finished.emit(success, msg)
        except Exception as e:  # noqa: BLE001 - never let a worker crash the app
            self.finished.emit(False, f"Download failed: {e}")


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------


def _section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("SectionLabel")
    return lbl


def _divider() -> QFrame:
    line = QFrame()
    line.setObjectName("FeedDivider")
    line.setFixedHeight(1)
    line.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return line


# ----------------------------------------------------------------------
# Main Window
# ----------------------------------------------------------------------


class MainWindow(QMainWindow):
    """Editorial, high-craft Warm Cream workspace for Cadence."""

    theme_changed = Signal(ThemeMode)
    engine_ready = Signal()  # emitted after a new model is installed/activated

    def __init__(
        self,
        db: Database,
        *,
        on_retry: Callable[[int], None],
        on_history_changed: Callable[[], None],
        on_dictionary_changed: Callable[[], None],
        on_open_window: Callable[[], None],
    ) -> None:
        super().__init__()
        self.setObjectName("RootCanvas")
        self.setWindowTitle("Cadence")
        self.setWindowIcon(cadence_app_icon())  # main window + Windows taskbar
        self.resize(1100, 720)
        self.setMinimumSize(900, 600)

        self.db = db
        self._controller = None
        self._on_retry = on_retry
        self._on_history_changed = on_history_changed
        self._on_dictionary_changed = on_dictionary_changed
        self._on_open_window = on_open_window

        self._settings_dialog: SettingsDialog | None = None
        self._nav_buttons: list[QPushButton] = []
        self._active_index = 0
        self._banner: QFrame | None = None
        self._model_jobs: dict[str, dict] = {}
        self._models_message: str = ""

        self._build_ui()

        # Lightweight, non-focus-stealing confirmation toast.
        self._toast_label = QLabel(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self._toast_label.setObjectName("Toast")
        self._toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast_label.setFixedHeight(30)
        self._toast_label.setMinimumWidth(168)
        self._toast_label.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._hide_toast)

        self.refresh_history()
        self._switch_page(0)

    # ------------------------------------------------------------------
    # Controller binding (called after CadenceController exists)
    # ------------------------------------------------------------------

    def _bind_controller(self, controller) -> None:
        self._controller = controller

    def _on_play_wav(self, audio_path: str) -> bool:
        """Play a saved dictation WAV through the Win32 mixer."""
        from cadence.core.sounds import play_wav_file

        return play_wav_file(audio_path)

    def show_toast(self, message: str) -> None:
        """Minimal bottom-center confirmation toast that fades after 1.5s."""
        if not hasattr(self, "_toast_label"):
            return
        self._toast_label.setText(message)
        self._toast_label.adjustSize()
        self._position_toast()
        self._toast_label.raise_()
        self._toast_label.show()
        self._toast_label.setWindowOpacity(1.0)
        self._toast_timer.start(1500)

    def _hide_toast(self) -> None:
        if hasattr(self, "_toast_label"):
            self._toast_label.hide()

    def _position_toast(self) -> None:
        """Keep the toast centered above the taskbar on resize."""
        if not hasattr(self, "_toast_label"):
            return
        geo = self.screen().availableGeometry() if self.screen() else self.geometry()
        w = self._toast_label.width()
        self._toast_label.move(
            geo.x() + (geo.width() - w) // 2,
            geo.y() + geo.height() - 96,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_toast()

    # ------------------------------------------------------------------
    # Theme: single source of truth. One click → whole UI switches.
    # ------------------------------------------------------------------

    def apply_theme(self, mode: ThemeMode) -> None:
        """Save, apply stylesheet, retint icons, repolish — one click, instant."""
        if getattr(self, "_applying_theme", False):
            return
        self._applying_theme = True
        try:
            set_theme_mode(mode)
            self.db.set_setting("theme", mode.value)
            app = QApplication.instance()
            if app:
                app.setStyleSheet(build_stylesheet(mode))
            clear_icon_cache()
            for widget in (self, self._settings_dialog):
                if widget is not None:
                    refresh_icon_widgets(widget)
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
                    widget.update()
            # Rebuild pages that embed per-model theme state
            self._rebuild_models_page()
            self.refresh_history()
            if self._settings_dialog is not None:
                self._settings_dialog.apply_theme(mode)
            self.theme_changed.emit(mode)
        finally:
            self._applying_theme = False

    def update_theme(self, mode: ThemeMode) -> None:
        """External callback entry (kept for __main__ compatibility)."""
        self.apply_theme(mode)

    def update_greeting(self, name: str) -> None:
        if hasattr(self, "_greeting"):
            self._greeting.setText(f"Welcome back, {name}" if name.strip() else "Welcome back")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("RootCanvas")
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---- Left Navigation Rail ------------------------------------
        rail = QWidget()
        rail.setObjectName("SidebarRail")
        rail.setFixedWidth(260)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(16, 22, 16, 18)
        rail_layout.setSpacing(4)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        logo = QLabel()
        logo.setObjectName("BrandLogo")
        logo.setFixedSize(32, 32)
        logo.setPixmap(cadence_logo_pixmap(32))
        logo.setScaledContents(False)
        brand_row.addWidget(logo)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(2)
        brand_text.setContentsMargins(0, 0, 0, 0)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title_row.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Cadence")
        title.setObjectName("BrandTitle")
        title_row.addWidget(title)
        local_badge = QLabel("LOCAL")
        local_badge.setObjectName("LocalBadge")
        title_row.addWidget(local_badge)
        title_row.addStretch()
        brand_text.addLayout(title_row)
        subtitle = QLabel("Voice Dictation")
        subtitle.setObjectName("BrandSubtitle")
        brand_text.addWidget(subtitle)
        brand_row.addLayout(brand_text)
        brand_row.addStretch()
        rail_layout.addLayout(brand_row)
        rail_layout.addSpacing(24)

        nav_items = [
            (IconName.HOME, "Home", 0),
            (IconName.DICTIONARY, "Dictionary", 1),
            (IconName.MODELS, "Models", 2),
            (IconName.SHORTCUTS, "Shortcuts", 3),
        ]
        for icon_name, label, idx in nav_items:
            btn = self._create_nav_button(icon_name, label, idx)
            rail_layout.addWidget(btn)
            self._nav_buttons.append(btn)

        rail_layout.addStretch()

        # GPU ready pill
        self._gpu_pill = QFrame()
        self._gpu_pill.setObjectName("GpuPill")
        pill_l = QHBoxLayout(self._gpu_pill)
        pill_l.setContentsMargins(10, 6, 10, 6)
        pill_l.setSpacing(6)
        gpu_dot = QFrame()
        gpu_dot.setFixedSize(8, 8)
        gpu_dot.setObjectName("GpuDot")
        pill_l.addWidget(gpu_dot)
        self._gpu_label = QLabel(f"Local · {readiness_label()}")
        self._gpu_label.setObjectName("GpuLabel")
        self._gpu_dot = gpu_dot
        pill_l.addWidget(self._gpu_label)
        pill_l.addStretch()
        rail_layout.addWidget(self._gpu_pill)
        rail_layout.addSpacing(12)

        # Bottom: Settings only (Account lives inside Settings)
        settings_btn = self._create_nav_button(IconName.SETTINGS, "Settings", 4)
        settings_btn.clicked.connect(self._open_settings)
        rail_layout.addWidget(settings_btn)
        self._nav_buttons.append(settings_btn)

        root_layout.addWidget(rail)

        # ---- Content sheet ------------------------------------------
        self._content_sheet = QFrame()
        self._content_sheet.setObjectName("ContentSheet")
        sheet_layout = QVBoxLayout(self._content_sheet)
        sheet_layout.setContentsMargins(0, 0, 0, 0)
        sheet_layout.setSpacing(0)

        self.stack = QStackedWidget()
        sheet_layout.addWidget(self.stack, 1)

        self._page_home = self._build_home_page()
        self._page_dictionary = self._build_dictionary_page()
        self._page_models = QWidget()
        self._page_models.setObjectName("ModelsPage")
        ml = QVBoxLayout(self._page_models)
        ml.setContentsMargins(32, 28, 32, 28)
        ml.setSpacing(16)
        self._models_layout = ml
        self._page_shortcuts = self._build_shortcuts_page()
        for page in (self._page_home, self._page_dictionary, self._page_models, self._page_shortcuts):
            self.stack.addWidget(page)
        self._refresh_models()

        root_layout.addWidget(self._content_sheet, 1)
        self.setCentralWidget(root)
        self.update_engine_status()

    # ------------------------------------------------------------------
    # Dynamic hardware / engine status (never a hardcoded GPU name)
    # ------------------------------------------------------------------

    _MODEL_SHORT_NAMES = {
        "parakeet_v3": "Parakeet v3",
        "canary_180m": "Canary 180M Flash",
        "whisper_small_en": "Whisper Small",
    }

    def _active_model_name(self) -> str:
        active_id = self.db.get_all_settings().get("asr_model_id", "")
        downloaded = downloaded_models()
        if not downloaded:
            return "No model installed"
        spec = next((m for m in downloaded if m.id == active_id), downloaded[0])
        return self._MODEL_SHORT_NAMES.get(spec.id, spec.name)

    def update_engine_status(self) -> None:
        """Refresh the sidebar pill and Engine Status from the live provider state."""
        label = readiness_label()
        is_gpu = gpu_ready()
        self._gpu_label.setText(f"Local · {label}")
        self._gpu_label.setToolTip(
            "CUDAExecutionProvider active" if is_gpu else "Running on CPU (CPUExecutionProvider)"
        )
        self._gpu_dot.setProperty("gpu", "true" if is_gpu else "false")
        self._gpu_dot.style().unpolish(self._gpu_dot)
        self._gpu_dot.style().polish(self._gpu_dot)
        name = self._active_model_name()
        if name == "No model installed":
            self._engine_status.setText("No model installed — download one in Models")
        else:
            self._engine_status.setText(f"Engine: {name} · {label}")

    def _create_nav_button(self, icon_name: IconName, label: str, index: int) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("NavButton")
        btn.setCheckable(True)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setProperty("index", index)
        lay = QHBoxLayout(btn)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)
        icon = nav_icon(icon_name, theme_icon_ink)
        icon.setFixedSize(20, 20)
        lay.addWidget(icon)
        text = QLabel(label)
        text.setObjectName("NavLabel")
        lay.addWidget(text)
        lay.addStretch()
        btn.clicked.connect(lambda _, i=index: self._switch_page(i))
        return btn

    def _set_active_nav(self, index: int) -> None:
        """Only ONE nav button is ever active at a time."""
        self._active_index = index
        for btn in self._nav_buttons:
            is_active = btn.property("index") == index
            btn.setProperty("active", "true" if is_active else "false")
            btn.setChecked(is_active)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.update()

    def _switch_page(self, index: int) -> None:
        self._set_active_nav(index)
        self.stack.setCurrentIndex(index)
        if index == 0:
            self.refresh_history()
        elif index == 1:
            self.refresh_dictionary()

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _build_home_page(self) -> QWidget:
        """Build the exact 2-column Home layout per spec."""
        page = QWidget()
        page.setObjectName("HomePage")
        outer = QHBoxLayout(page)
        outer.setContentsMargins(32, 28, 32, 28)
        outer.setSpacing(24)

        # ========== LEFT COLUMN (flex 1) ==========
        left_col = QWidget()
        left_col.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        left_layout = QVBoxLayout(left_col)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(16)

        # Greeting - Lora bold 28px
        settings = self.db.get_all_settings()
        name = settings.get("user_name", "").strip()
        self._greeting = QLabel(f"Welcome back, {name}" if name else "Welcome back")
        self._greeting.setObjectName("GreetingLabel")
        left_layout.addWidget(self._greeting)

        # Row: TODAY'S DICTATIONS eyebrow + Search box
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        eyebrow = QLabel("TODAY'S DICTATIONS")
        eyebrow.setObjectName("SectionLabel")
        header_row.addWidget(eyebrow)
        header_row.addStretch()
        self._search_input = QLineEdit()
        self._search_input.setObjectName("HomeSearch")
        self._search_input.setPlaceholderText("Search transcripts…")
        self._search_input.setClearButtonEnabled(True)
        self._search_input.setFixedWidth(280)
        self._search_input.textChanged.connect(self.refresh_history)
        header_row.addWidget(self._search_input)
        left_layout.addLayout(header_row)

        # Unified white card with dictation rows
        self._feed_card = QFrame()
        self._feed_card.setObjectName("FeedCard")
        fl = QVBoxLayout(self._feed_card)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(0)

        self._feed_area = QScrollArea()
        self._feed_area.setObjectName("HomeScrollArea")
        self._feed_area.setWidgetResizable(True)
        self._feed_area.setFrameShape(QFrame.Shape.NoFrame)
        self._feed_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._feed_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._feed_area.verticalScrollBar().setSingleStep(48)
        viewport = QWidget()
        viewport.setObjectName("HomeScrollViewport")
        viewport.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._feed_layout = QVBoxLayout(viewport)
        self._feed_layout.setContentsMargins(16, 8, 16, 8)
        self._feed_layout.setSpacing(0)
        self._feed_area.setWidget(viewport)
        fl.addWidget(self._feed_area)

        left_layout.addWidget(self._feed_card, 1)

        # Welcome banner (hidden until onboarding)
        self._banner = QFrame()
        self._banner.setObjectName("WelcomeBanner")
        self._banner.setVisible(False)
        bl = QHBoxLayout(self._banner)
        bl.setContentsMargins(16, 12, 16, 12)
        bl.setSpacing(10)
        bt = QLabel("Ready to dictate! Hold Alt+1 (or tap Ctrl+2) anywhere on Windows. You can customize your shortcuts anytime in Settings.")
        bt.setObjectName("WelcomeBannerText")
        bt.setWordWrap(True)
        bl.addWidget(bt, 1)
        bd = QPushButton("Dismiss")
        bd.setObjectName("WelcomeBannerDismiss")
        bd.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        bd.clicked.connect(self._dismiss_banner)
        bl.addWidget(bd)
        left_layout.addWidget(self._banner)

        outer.addWidget(left_col, 1)

        # ========== RIGHT COLUMN (230px fixed) ==========
        right_col = QWidget()
        right_col.setFixedWidth(230)
        right_col.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(12)

        # 3 centered stat cards
        stats = self.db.get_lifetime_stats()
        total_words = getattr(stats, "total_words", 0)
        avg_wpm = getattr(stats, "avg_wpm", 0)
        day_streak = getattr(stats, "day_streak", 0)

        stat_cards_data = [
            ("total words", format_number_compact(total_words)),
            ("wpm", format_number_compact(int(avg_wpm))),
            ("day streak", format_number_compact(day_streak)),
        ]

        for title, value in stat_cards_data:
            card = StatCard(title, value)
            right_layout.addWidget(card)

        right_layout.addStretch()

        # Engine Status card
        engine = QFrame()
        engine.setObjectName("EngineCard")
        el = QVBoxLayout(engine)
        el.setContentsMargins(18, 16, 18, 16)
        el.setSpacing(8)
        eh = QLabel("Engine Status")
        eh.setObjectName("SectionLabel")
        el.addWidget(eh)
        self._engine_status = QLabel(f"Engine: {self._active_model_name()} · {readiness_label()}")
        self._engine_status.setObjectName("EngineStatusLabel")
        el.addWidget(self._engine_status)
        
        # Start Dictation — single button with an icon (text can never overlap)
        start_btn = QPushButton("Start Dictation")
        start_btn.setObjectName("PrimaryButton")
        start_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        start_btn.setIcon(QIcon(_get_icon_pixmap(IconName.PLAY, 15, THEME.accent_text)))
        start_btn.setIconSize(QSize(15, 15))
        start_btn.setMinimumHeight(38)
        start_btn.clicked.connect(self._on_start_dictation)
        self._start_btn = start_btn
        el.addWidget(start_btn)

        right_layout.addWidget(engine)

        outer.addWidget(right_col)

        return page

    def _on_start_dictation(self) -> None:
        if self._controller and hasattr(self._controller, "toggle_recording"):
            self._controller.toggle_recording()

    def _dismiss_banner(self) -> None:
        self._banner.setVisible(False)
        self.db.set_setting("welcome_banner_dismissed", "true")

    def show_welcome_banner(self) -> None:
        if self.db.get_all_settings().get("welcome_banner_dismissed", "false").lower() == "true":
            return
        self._banner.setVisible(True)

    # ------------------------------------------------------------------
    # Home feed
    # ------------------------------------------------------------------

    def refresh_history(self) -> None:
        """Populate the Home feed with visible rows (fixes the empty-box bug)."""
        import logging

        log = logging.getLogger("cadence.ui.main_window")
        while self._feed_layout.count() > 0:
            item = self._feed_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        query = self._search_input.text() if hasattr(self, "_search_input") else ""
        entries = self.db.list_transcriptions(search=query)
        for entry in entries:
            card = HomeFeedCard(
                entry,
                on_copy=self._on_copy,
                on_retry=self._on_retry,
                on_delete=self._on_delete,
                on_play=self._on_play_wav,
                on_toast=self.show_toast,
            )
            self._feed_layout.addWidget(card)
            self._feed_layout.addWidget(_divider())
        self._feed_layout.addStretch()
        log.info("home feed refreshed: %d rows visible", len(entries))

    def _on_copy(self, text: str) -> None:
        copy_to_clipboard(text)
        self.show_toast("Copied to clipboard")

    def _on_delete(self, entry_id: int) -> None:
        self.db.delete_transcription(entry_id)
        self.refresh_history()

    # ------------------------------------------------------------------
    # Dictionary page
    # ------------------------------------------------------------------

    def _build_dictionary_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("DictionaryPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)
        layout.addWidget(_section_label("DICTIONARY"))
        self._dict_search = QLineEdit()
        self._dict_search.setObjectName("DictionarySearch")
        self._dict_search.setPlaceholderText("Search dictionary…")
        self._dict_search.textChanged.connect(self.refresh_dictionary)
        layout.addWidget(self._dict_search)

        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self._dict_input = QLineEdit()
        self._dict_input.setObjectName("DictionaryAddInput")
        self._dict_input.setPlaceholderText("Add a word or term…")
        self._dict_input.returnPressed.connect(self._add_dictionary_word)
        add_row.addWidget(self._dict_input, 1)
        add_btn = QPushButton("Add")
        add_btn.setObjectName("PrimaryButton")
        add_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        add_btn.clicked.connect(self._add_dictionary_word)
        self._dict_add_btn = add_btn
        add_row.addWidget(add_btn)

        import_btn = QPushButton("Import")
        import_btn.setObjectName("SecondaryButton")
        import_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        import_btn.clicked.connect(self._import_dictionary)
        self._dict_import_btn = import_btn
        add_row.addWidget(import_btn)
        layout.addLayout(add_row)

        tip = QLabel(
            "Tip: Import custom words or phrases from .txt, .csv, .json, or .srt files."
        )
        tip.setObjectName("DialogSubtitle")
        tip.setWordWrap(False)
        layout.addWidget(tip)

        scroll = QScrollArea()
        scroll.setObjectName("DictionaryScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        viewport = QWidget()
        viewport.setObjectName("DictionaryViewport")
        self._dict_list = QVBoxLayout(viewport)
        self._dict_list.setContentsMargins(0, 0, 4, 0)
        self._dict_list.setSpacing(0)
        scroll.setWidget(viewport)
        layout.addWidget(scroll, 1)
        self.refresh_dictionary()
        return page

    def _add_dictionary_word(self) -> None:
        """Insert the typed term immediately (Enter or Add), clear, and refresh."""
        if not hasattr(self, "_dict_input"):
            return
        text = self._dict_input.text().strip()
        if not text:
            return
        self.db.add_dictionary_word(text, category="manual")
        self._dict_input.clear()
        self.refresh_dictionary()
        self._on_dictionary_changed()

    def _import_dictionary(self) -> None:
        """Open the dictionary import dialog from the main Dictionary page."""
        from cadence.ui.widgets import DictionaryImportDialog

        dialog = DictionaryImportDialog(self)
        if dialog.exec():
            for word in dialog.get_words():
                self.db.add_dictionary_word(word, category="manual")
            self.refresh_dictionary()
            self._on_dictionary_changed()

    def _pin_dictionary_word(self, word_id: int) -> None:
        self.db.promote_dictionary_word(word_id)
        self.refresh_dictionary()

    def _delete_dictionary_word(self, word_id: int) -> None:
        self.db.delete_dictionary_word(word_id)
        self.refresh_dictionary()
        self._on_dictionary_changed()

    def refresh_dictionary(self) -> None:
        while self._dict_list.count() > 0:
            item = self._dict_list.takeAt(0)
            if item.widget():
                widget = item.widget()
                widget.setParent(None)
                widget.deleteLater()
        query = self._dict_search.text() if hasattr(self, "_dict_search") else ""
        words = self.db.list_dictionary(search=query)
        for word in words:
            row = DictionaryRow(
                word,
                on_pin=self._pin_dictionary_word,
                on_delete=self._delete_dictionary_word,
            )
            row.setObjectName("DictionaryRow")
            self._dict_list.addWidget(row)
        self._dict_list.addStretch()

    def _build_shortcuts_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("ShortcutsPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)
        layout.addWidget(_section_label("GLOBAL SHORTCUTS"))
        s = self.db.get_all_settings()
        rows = [
            ("Hold to talk", s.get("hotkey_hold", "alt+1")),
            ("Toggle dictation", s.get("hotkey_toggle", "ctrl+2")),
            ("Cancel", s.get("hotkey_cancel", "esc")),
            ("Copy last transcript", s.get("hotkey_copy_last", "alt+3")),
            ("Open Cadence", s.get("hotkey_open_app", "alt+shift+c")),
        ]
        for label, spec in rows:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addStretch()
            cap = QLabel(spec.upper())
            cap.setObjectName("KeycapButton")
            row.addWidget(cap)
            layout.addLayout(row)
            line = QFrame()
            line.setFixedHeight(1)
            line.setObjectName("FeedDivider")
            layout.addWidget(line)
        layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Models page
    # ------------------------------------------------------------------

    def _refresh_models(self) -> None:
        """Clear ALL widgets/layouts, then render exactly the 3 registry cards.

        Idempotent: calling this repeatedly never duplicates cards or leaves a
        stale scroll area behind. Used on first build, on every theme switch, and
        after each download / delete.
        """
        layout = self._models_layout
        self._clear_layout(layout)

        layout.addWidget(_section_label("LOCAL SPEECH MODELS"))
        if getattr(self, "_models_message", ""):
            msg = QLabel(self._models_message)
            msg.setObjectName("ModelStatus")
            msg.setWordWrap(True)
            layout.addWidget(msg)

        scroll = QScrollArea()
        scroll.setObjectName("ModelsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(10)

        active_id = self.db.get_all_settings().get("asr_model_id", "")
        downloaded = downloaded_models()

        if not downloaded:
            empty = QLabel("No model installed — download one in Models")
            empty.setObjectName("ModelStatus")
            empty.setProperty("status", "error")
            il.addWidget(empty)

        for spec in list_models():
            il.addWidget(self._build_model_card(spec, active_id, downloaded))
        il.addStretch()
        scroll.setWidget(inner)
        layout.addWidget(scroll, 1)

    # Backwards-compatible name (theme refresh calls this)
    def _rebuild_models_page(self) -> None:
        self._refresh_models()

    @staticmethod
    def _clear_layout(layout) -> None:
        """Detach + delete every item so nothing survives to duplicate."""
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)  # removes from findChildren immediately
                widget.deleteLater()
                continue
            child = item.layout()
            if child is not None:
                MainWindow._clear_layout(child)

    def _build_model_card(self, spec: ModelSpec, active_id: str, downloaded: list[ModelSpec]) -> QFrame:
        card = QFrame()
        card.setObjectName("ModelCard")
        card.setProperty("selected", "true" if spec.id == active_id else "false")
        cl = QHBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(14)

        icon = QLabel()
        icon.setFixedSize(40, 40)
        icon.setObjectName("ModelIcon")
        icon.setPixmap(cadence_logo_pixmap(36))
        cl.addWidget(icon)

        info = QVBoxLayout()
        info.setSpacing(2)
        name = QLabel(spec.name)
        name.setObjectName("ModelName")
        meta = QLabel(f"{spec.size_mb:,} MB  ·  Grade {spec.grade}  ·  English")
        meta.setObjectName("ModelMeta")
        info.addWidget(name)
        info.addWidget(meta)
        cl.addLayout(info, 1)

        badge = QLabel(f"Grade {spec.grade}")
        badge.setObjectName("ModelBadge")
        badge.setProperty("grade", spec.grade)
        cl.addWidget(badge)

        found = is_model_downloaded(spec) or spec.id in {m.id for m in downloaded}
        job = self._model_jobs.get(spec.id)

        if spec.id == active_id:
            status_text, status_kind = "Active", "ready"
        elif found:
            status_text, status_kind = "Downloaded", "ready"
        else:
            status_text, status_kind = "Not downloaded", ""

        status = QLabel(status_text)
        status.setObjectName("ModelStatus")
        status.setProperty("status", status_kind)
        status.style().unpolish(status)
        status.style().polish(status)

        actions = QVBoxLayout()
        actions.setSpacing(6)

        if job is not None:
            self._attach_download_ui(spec, actions, job)
        else:
            btn = QPushButton()
            if spec.id == active_id:
                btn.setObjectName("ModelActionBtn")
                btn.setText("Active")
                btn.setEnabled(False)
            elif found:
                btn.setObjectName("ModelActionBtn")
                btn.setText("Select")
                btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                btn.clicked.connect(lambda _, s=spec: self._select_model(s))
            else:
                btn.setObjectName("ModelDownloadBtn")
                btn.setText("Download")
                btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                btn.clicked.connect(lambda _, s=spec: self._download_model(s))
            actions.addWidget(btn)

            if found:
                del_btn = QPushButton("Delete")
                del_btn.setObjectName("ModelDeleteBtn")
                del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                del_btn.setToolTip(f"Remove {spec.name} from disk (~{spec.size_mb:,} MB).")
                del_btn.clicked.connect(lambda _, s=spec: self._delete_model(s))
                actions.addWidget(del_btn)

        cl.addLayout(actions)
        cl.addWidget(status)
        return card

    def _attach_download_ui(self, spec: ModelSpec, actions: QVBoxLayout, job: dict) -> None:
        progress = QProgressBar()
        progress.setObjectName("ModelProgress")
        progress.setRange(0, 100)
        progress.setValue(0)
        progress.setTextVisible(False)
        progress.setFixedHeight(8)

        eta = QLabel("Starting…")
        eta.setObjectName("ModelStatus")
        eta.setProperty("status", "")
        eta.setWordWrap(True)

        cancel = QPushButton("Cancel")
        cancel.setObjectName("ModelCancelBtn")
        cancel.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        cancel.setFixedWidth(84)
        cancel.clicked.connect(lambda _, s=spec: self._cancel_download(s))

        job["progress"] = progress
        job["eta"] = eta
        job["cancel"] = cancel
        actions.addWidget(progress)
        actions.addWidget(eta)
        actions.addWidget(cancel)

    def _select_model(self, spec: ModelSpec) -> None:
        activate_model(self.db, spec)
        self._models_message = f"{spec.name} is now active."
        self.update_engine_status()
        self._refresh_models()

    def _delete_model(self, spec: ModelSpec) -> None:
        """Physically remove a downloaded model from disk after confirmation."""
        answer = QMessageBox.question(
            self,
            "Delete model",
            f"Delete {spec.name}?\n\nThis frees ~{spec.size_mb:,} MB and removes it from disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        was_active = (
            self.db.get_all_settings().get("asr_model_id", default_model().id) == spec.id
        )
        ok, msg = delete_model(spec)
        if ok and was_active:
            remaining = [m for m in downloaded_models() if m.id != spec.id]
            if remaining:
                activate_model(self.db, remaining[0])
            else:
                self.db.set_setting("asr_model_id", "")
                self.db.set_setting("parakeet_model_dir", "")
                self.db.set_setting("asr_provider", "parakeet_onnx")
                msg += " No model installed — download one in Models."
        self._models_message = msg
        self.update_engine_status()
        self._refresh_models()

    def _cancel_download(self, spec: ModelSpec) -> None:
        job = self._model_jobs.get(spec.id)
        if job is None:
            return
        job["worker"].cancel()
        cancel = job.get("cancel")
        if cancel is not None:
            try:
                cancel.setText("Cancelling…")
                cancel.setEnabled(False)
            except RuntimeError:
                pass

    def _download_model(self, spec: ModelSpec) -> None:
        if spec.id in self._model_jobs:
            return
        self._models_message = ""
        thread = QThread(self)
        worker = ModelDownloadWorker(spec, local_search_dirs())
        worker.moveToThread(thread)
        job: dict = {
            "thread": thread,
            "worker": worker,
            "spec": spec,
            "progress": None,
            "eta": None,
            "cancel": None,
        }
        self._model_jobs[spec.id] = job

        def on_progress(downloaded: int, total: int, eta: float) -> None:
            current = self._model_jobs.get(spec.id)
            if current is None:
                return
            pct = int(downloaded / total * 100) if total else 0
            mb = downloaded / (1024 * 1024)
            total_mb = total / (1024 * 1024) if total else 0
            try:
                bar = current.get("progress")
                if bar is not None:
                    bar.setValue(pct)
                label = current.get("eta")
                if label is not None:
                    if total:
                        label.setText(
                            f"{pct}%  ·  {mb:.1f}/{total_mb:.1f} MB  ·  ETA ~{int(eta)}s"
                        )
                    else:
                        label.setText(f"{mb:.1f} MB downloaded…")
            except RuntimeError:
                pass  # widgets were rebuilt mid-download

        def on_finished(ok: bool, msg: str) -> None:
            self._model_jobs.pop(spec.id, None)
            thread.quit()
            try:
                thread.wait(3000)
            except RuntimeError:
                pass
            if ok:
                ok2, msg2 = verify_model_loads(spec)
                if ok2:
                    activate_model(self.db, spec)
                    self.db.set_setting("parakeet_model_dir", str(spec.model_dir()))
                    self._models_message = msg
                    # Auto-ready: warm the newly installed model immediately,
                    # with no re-onboarding required.
                    self.engine_ready.emit()
                else:
                    self._models_message = f"Verification failed: {msg2}"
            else:
                self._models_message = msg
            self.update_engine_status()
            self._refresh_models()

        worker.progress.connect(on_progress, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(on_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        thread.start()
        self._refresh_models()

    # ------------------------------------------------------------------
    # Settings dialog
    # ------------------------------------------------------------------

    def _open_settings(self) -> None:
        if self._settings_dialog is not None:
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        dlg = SettingsDialog(self.db, self)
        self._settings_dialog = dlg
        dlg.theme_changed.connect(self.apply_theme)
        dlg.finished.connect(self._on_settings_closed)
        dlg.resize(860, 620)
        dlg.setMinimumSize(860, 620)
        # Center over MainWindow
        if self.isVisible():
            dlg.move(self.frameGeometry().center() - dlg.rect().center())
        dlg.show()

    def _on_settings_closed(self) -> None:
        self._settings_dialog = None
        self.refresh_history()


# ----------------------------------------------------------------------
# Settings dialog
# ----------------------------------------------------------------------


class SettingsDialog(QDialog):
    theme_changed = Signal(ThemeMode)

    def __init__(self, db: Database, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — Cadence")
        self.setObjectName("SettingsDialog")
        self.setModal(False)
        self.db = db
        self._tabs: list[QPushButton] = []
        self._active_tab = 0
        self._controller = getattr(parent, "_controller", None) if parent is not None else None

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        split = QHBoxLayout()
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)

        sidebar = QWidget()
        sidebar.setObjectName("SettingsSidebar")
        sidebar.setFixedWidth(220)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(16, 22, 16, 18)
        sl.setSpacing(4)

        brand = QVBoxLayout()
        brand.setSpacing(0)
        bt = QLabel("Cadence")
        bt.setObjectName("BrandTitle")
        brand.addWidget(bt)
        bs = QLabel("Settings")
        bs.setObjectName("BrandSubtitle")
        brand.addWidget(bs)
        sl.addLayout(brand)
        sl.addSpacing(24)

        tab_items = [
            ("Profile", 0),
            ("Engine && AI", 1),      # && renders a literal & in QPushButton text
            ("Microphone", 2),
            ("Shortcuts", 3),
            ("Sound Cues", 4),
            ("Plans", 5),
        ]
        for label, idx in tab_items:
            btn = QPushButton(label)
            btn.setObjectName("SettingsNavButton")
            btn.setCheckable(True)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setProperty("index", idx)
            btn.clicked.connect(lambda _, i=idx: self._switch_settings_tab(i))
            sl.addWidget(btn)
            self._tabs.append(btn)

        sl.addStretch()

        acc = QPushButton("Account")
        acc.setObjectName("SettingsNavButton")
        acc.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        acc.clicked.connect(lambda: self._switch_settings_tab(0))
        sl.addWidget(acc)

        split.addWidget(sidebar)

        self._stack = QStackedWidget()
        self._stack.setObjectName("SettingsContent")
        self._pages = [
            self._build_profile_page(),
            self._build_engine_page(),
            self._build_mic_page(),
            self._build_shortcuts_page(),
            self._build_sound_page(),
            self._build_plans_page(),
        ]
        for p in self._pages:
            self._stack.addWidget(p)
        split.addWidget(self._stack, 1)

        v.addLayout(split)
        self._switch_settings_tab(0)
        self._sync_startup_state()

    # ---- startup state --------------------------------------------------

    def _sync_startup_state(self) -> None:
        """Re-read the live Windows Run key on every open and sync the DB."""
        enabled = is_startup_enabled()
        self.db.set_setting("launch_at_startup", "true" if enabled else "false")
        toggle = getattr(self, "_startup_toggle", None)
        if toggle is not None:
            toggle.setChecked(enabled)  # programmatic: snaps thumb, no signal

    # ---- theme ---------------------------------------------------------

    def apply_theme(self, mode: ThemeMode) -> None:
        """Update dialog's theme state and visuals without re-emitting signal."""
        if getattr(self, "_applying_theme", False):
            return
        self._applying_theme = True
        try:
            self._sync_theme_buttons(mode)
            refresh_icon_widgets(self)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()
        finally:
            self._applying_theme = False

    def _sync_theme_buttons(self, mode: ThemeMode | None = None) -> None:
        """Highlight the active theme button on first open and every change."""
        mode = mode or THEME.mode
        for button, button_mode in (
            (getattr(self, "_theme_cream", None), ThemeMode.WARM_CREAM),
            (getattr(self, "_theme_espresso", None), ThemeMode.WARM_ESPRESSO),
        ):
            if button is None:
                continue
            button.setProperty("active", "true" if button_mode == mode else "false")
            button.style().unpolish(button)
            button.style().polish(button)

    def _on_theme_clicked(self, mode: ThemeMode) -> None:
        self.theme_changed.emit(mode)

    # ---- tabs ----------------------------------------------------------

    def _switch_settings_tab(self, index: int) -> None:
        self._active_tab = index
        for btn in self._tabs:
            active = btn.property("index") == index
            btn.setProperty("active", "true" if active else "false")
            btn.setChecked(active)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._stack.setCurrentIndex(index)

    # ---- pages ---------------------------------------------------------

    def _card(self, title: str) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        return card

    def _build_profile_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        card = self._card("PROFILE")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(12)

        s = self.db.get_all_settings()
        name_lbl = QLabel("Your name")
        name_lbl.setObjectName("SectionLabel")
        cl.addWidget(name_lbl)
        self._name_input = QLineEdit(s.get("user_name", ""))
        self._name_input.setPlaceholderText("What should Cadence call you?")
        self._name_input.textChanged.connect(self._on_name_changed)
        cl.addWidget(self._name_input)

        theme_lbl = QLabel("Theme")
        theme_lbl.setObjectName("SectionLabel")
        cl.addWidget(theme_lbl)
        theme_row = QHBoxLayout()
        theme_row.setSpacing(10)
        self._theme_cream = QPushButton("Warm Cream")
        self._theme_cream.setObjectName("ThemeBtn")
        self._theme_espresso = QPushButton("Warm Espresso")
        self._theme_espresso.setObjectName("ThemeBtn")
        self._theme_cream.clicked.connect(lambda: self._on_theme_clicked(ThemeMode.WARM_CREAM))
        self._theme_espresso.clicked.connect(lambda: self._on_theme_clicked(ThemeMode.WARM_ESPRESSO))
        theme_row.addWidget(self._theme_cream)
        theme_row.addWidget(self._theme_espresso)
        theme_row.addStretch()
        cl.addLayout(theme_row)
        self._sync_theme_buttons(THEME.mode)

        s_row = QHBoxLayout()
        s_row.addWidget(QLabel("Launch at startup"))
        s_row.addStretch()
        # The live Windows Run key is the source of truth; the DB value is
        # synced to it so both agree the moment Settings opens.
        startup_enabled = is_startup_enabled()
        self.db.set_setting("launch_at_startup", "true" if startup_enabled else "false")
        self._startup_toggle = SmoothToggleSwitch(startup_enabled)
        self._startup_toggle.toggled.connect(self._on_startup_toggled)
        s_row.addWidget(self._startup_toggle)
        cl.addLayout(s_row)

        layout.addWidget(card)
        layout.addStretch()
        return page

    def _on_name_changed(self, name: str) -> None:
        """Persist the user's name as they type and keep the greeting live."""
        self.db.set_setting("user_name", name.strip())
        parent = self.parent()
        if parent is not None and hasattr(parent, "update_greeting"):
            parent.update_greeting(name.strip())

    def _on_startup_toggled(self, checked: bool) -> None:
        ok = set_startup_enabled(checked)
        actual = checked if ok else not checked
        if not ok:
            self._startup_toggle.setChecked(actual)
        # Keep the database flag synced with what Windows actually has.
        self.db.set_setting("launch_at_startup", "true" if actual else "false")

    def _build_engine_page(self) -> QWidget:
        page = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        s = self.db.get_all_settings()

        asr_card = self._card("SPEECH RECOGNITION (LOCAL PARAKEET V3)")
        al = QVBoxLayout(asr_card)
        al.setContentsMargins(16, 16, 16, 16)
        al.setSpacing(10)

        al.addWidget(QLabel("ASR Provider"))
        self._asr_provider = QComboBox()
        self._asr_provider.addItems(["parakeet_onnx", "parakeet_http", "cloud_openai"])
        self._asr_provider.setCurrentText(s.get("asr_provider", "parakeet_onnx"))
        al.addWidget(self._asr_provider)

        al.addWidget(QLabel("Local Parakeet v3 ONNX Folder"))
        self._parakeet_dir = QLineEdit(s.get("parakeet_model_dir", ""))
        self._parakeet_dir.setPlaceholderText("Path to your Parakeet v3 ONNX folder")
        al.addWidget(self._parakeet_dir)

        al.addWidget(QLabel("Parakeet HTTP URL"))
        self._parakeet_http = QLineEdit(s.get("parakeet_http_url", "http://127.0.0.1:8000/v1/audio/transcriptions"))
        al.addWidget(self._parakeet_http)

        layout.addWidget(asr_card)

        llm_card = self._card("FAST LLM CLEANUP + AUTO-DICTIONARY")
        ll = QVBoxLayout(llm_card)
        ll.setContentsMargins(16, 16, 16, 16)
        ll.setSpacing(10)

        ll.addWidget(QLabel("Enable LLM cleanup"))
        self._llm_enabled = QCheckBox("Use Groq (openai/gpt-oss-20b) to clean up transcripts")
        self._llm_enabled.setChecked(s.get("llm_enabled", "true").lower() == "true")
        ll.addWidget(self._llm_enabled)

        ll.addWidget(QLabel("Base URL"))
        self._llm_base_url = QLineEdit(s.get("llm_base_url", "https://api.groq.com/openai/v1"))
        ll.addWidget(self._llm_base_url)

        ll.addWidget(QLabel("Model"))
        self._llm_model = QLineEdit(s.get("llm_model", "openai/gpt-oss-20b"))
        ll.addWidget(self._llm_model)

        ll.addWidget(QLabel("API key (saved once, never shown again)"))
        self._llm_api_key = QLineEdit()
        self._llm_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._llm_api_key.setPlaceholderText("••••  Type to replace the saved key")
        ll.addWidget(self._llm_api_key)

        ll.addWidget(QLabel("Auto-learn new terms to custom dictionary"))
        self._auto_dict = QCheckBox("Auto-learn dictionary")
        self._auto_dict.setChecked(s.get("auto_learn_dictionary", "true").lower() == "true")
        ll.addWidget(self._auto_dict)

        layout.addWidget(llm_card)

        retention_card = self._card("RETENTION")
        rl = QVBoxLayout(retention_card)
        rl.setContentsMargins(16, 16, 16, 16)
        rl.setSpacing(10)
        rl.addWidget(QLabel("Keep transcripts & audio for (hours)"))
        self._retention_spin = QSpinBox()
        self._retention_spin.setRange(1, 720)
        self._retention_spin.setValue(int(s.get("retention_hours", "48") or 48))
        rl.addWidget(self._retention_spin)
        layout.addWidget(retention_card)

        save_btn = QPushButton("Save")
        save_btn.setObjectName("PrimaryButton")
        save_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        save_btn.clicked.connect(self._save_engine_settings)
        self._engine_save_btn = save_btn
        for field in (self._parakeet_dir, self._parakeet_http, self._llm_base_url, self._llm_model, self._llm_api_key):
            field.textChanged.connect(self._on_engine_field_changed)
        self._asr_provider.currentTextChanged.connect(self._on_engine_field_changed)
        self._llm_enabled.stateChanged.connect(self._on_engine_field_changed)
        self._auto_dict.stateChanged.connect(self._on_engine_field_changed)
        self._retention_spin.valueChanged.connect(self._on_engine_field_changed)
        layout.addWidget(save_btn)
        layout.addStretch()

        scroll.setWidget(inner)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    def _on_engine_field_changed(self, *_args) -> None:
        """Mark the engine form dirty; values commit on the Save button."""
        if getattr(self, "_engine_save_btn", None) is not None:
            self._engine_save_btn.setEnabled(True)

    def _save_engine_settings(self) -> None:
        s = self.db.get_all_settings()
        self.db.set_setting("asr_provider", self._asr_provider.currentText())
        self.db.set_setting("parakeet_model_dir", self._parakeet_dir.text().strip())
        self.db.set_setting("parakeet_http_url", self._parakeet_http.text().strip())
        self.db.set_setting("llm_enabled", "true" if self._llm_enabled.isChecked() else "false")
        self.db.set_setting("auto_learn_dictionary", "true" if self._auto_dict.isChecked() else "false")
        self.db.set_setting("llm_base_url", self._llm_base_url.text().strip())
        self.db.set_setting("llm_model", self._llm_model.text().strip())
        # NEVER overwrite a saved key with a blank/masked value — only write when typed
        new_key = self._llm_api_key.text().strip()
        if new_key:
            self.db.set_setting("llm_api_key", new_key)
        self.db.set_setting("retention_hours", str(self._retention_spin.value()))
        self.db.purge_expired()
        parent = self.parent()
        if parent is not None and hasattr(parent, "refresh_history"):
            parent.refresh_history()

    def _build_mic_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        card = self._card("MICROPHONE")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(10)

        s = self.db.get_all_settings()
        cl.addWidget(QLabel("Input device (active WASAPI devices only)"))
        self._mic_combo = QComboBox()
        for idx, name in AudioRecorder.list_input_devices():
            self._mic_combo.addItem(name, idx)
        cur = s.get("audio_device_index", "")
        if cur.isdigit():
            self._mic_combo.setCurrentIndex(self._mic_combo.findData(int(cur)))
        self._mic_combo.currentTextChanged.connect(self._on_engine_field_changed)
        cl.addWidget(self._mic_combo)

        row = QHBoxLayout()
        row.addWidget(QLabel("Apply"))
        row.addStretch()
        apply_mic = QPushButton("Apply")
        apply_mic.setObjectName("SecondaryButton")
        apply_mic.clicked.connect(self._apply_mic)
        row.addWidget(apply_mic)
        cl.addLayout(row)

        layout.addWidget(card)
        layout.addStretch()
        return page

    def _apply_mic(self) -> None:
        idx = self._mic_combo.currentData()
        self.db.set_setting("audio_device_index", str(idx) if idx is not None else "")
        if self._controller is not None and hasattr(self._controller, "update_audio_device"):
            self._controller.update_audio_device(idx)

    def _build_shortcuts_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)
        layout.addWidget(_section_label("GLOBAL SHORTCUTS"))
        s = self.db.get_all_settings()
        rows = [
            ("Hold to talk", s.get("hotkey_hold", "alt+1")),
            ("Toggle dictation", s.get("hotkey_toggle", "ctrl+2")),
            ("Cancel", s.get("hotkey_cancel", "esc")),
            ("Copy last transcript", s.get("hotkey_copy_last", "alt+3")),
            ("Open Cadence", s.get("hotkey_open_app", "alt+shift+c")),
        ]
        for label, spec in rows:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addStretch()
            cap = QLabel(spec.upper())
            cap.setObjectName("KeycapButton")
            row.addWidget(cap)
            layout.addLayout(row)
            line = QFrame()
            line.setFixedHeight(1)
            line.setObjectName("FeedDivider")
            layout.addWidget(line)
        layout.addStretch()
        return page

    def _build_sound_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        card = self._card("DICTATION SOUNDS")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(10)

        s = self.db.get_all_settings()
        row = QHBoxLayout()
        row.addWidget(QLabel("Enable sound cues"))
        row.addStretch()
        self._sound_toggle = SmoothToggleSwitch(s.get("sound_cues", "true").lower() == "true")
        self._sound_toggle.toggled.connect(self._on_sound_cues_toggled)
        row.addWidget(self._sound_toggle)
        cl.addLayout(row)

        test_btn = QPushButton("Test Sounds")
        test_btn.setObjectName("SecondaryButton")
        test_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        from cadence.core.sounds import play_test

        test_btn.clicked.connect(play_test)
        cl.addWidget(test_btn)

        layout.addWidget(card)
        layout.addStretch()
        return page

    def _on_sound_cues_toggled(self, enabled: bool) -> None:
        self.db.set_setting("sound_cues", "true" if enabled else "false")
        if self._controller is not None and hasattr(self._controller, "update_sound_cues"):
            self._controller.update_sound_cues(enabled)
        self.show_toast("Sound cues enabled" if enabled else "Sound cues muted")

    def _build_plans_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        card = self._card("PLAN")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(10)

        plan = QLabel("Cadence Personal — Free Forever")
        plan.setObjectName("PageTitle")
        cl.addWidget(plan)
        sub = QLabel("Unlimited local dictation. No subscription, no usage caps.")
        sub.setObjectName("PageSubtitle")
        cl.addWidget(sub)
        cl.addStretch()
        layout.addWidget(card)
        layout.addStretch()
        return page