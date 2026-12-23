"""Main Cadence window — Warm Cream shell with Home feed, Dictionary, Models, Shortcuts, Settings."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QEvent, QThread, QObject, QTimer, Signal, Slot, QSize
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
    QFileDialog,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from cadence.config import DEFAULT_SETTINGS, THEME, ThemeMode, get_meetings_dir, set_theme_mode
from cadence.core.audio import AudioRecorder
from cadence.core.database import Database
from cadence.core.hardware import gpu_ready, readiness_label
from cadence.core.transcriber import active_engine_label, effective_asr_provider, local_engine_label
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
from cadence.core.audio import SYSTEM_DEFAULT_MIC_LABEL
from cadence.ui.icons import (
    IconName,
    _get_icon_pixmap,
    brand_logo,
    cadence_app_icon,
    cadence_logo_pixmap,
    clear_icon_cache,
    crisp_ink,
    nav_icon,
    refresh_icon_widgets,
    theme_icon_ink,
)
from cadence.core.downloader import DownloadTelemetry
from cadence.ui.onboarding import ModelDownloadWorker, OnboardingWizard
from cadence.ui.theme import apply_tooltip_palette, build_stylesheet, style_meeting_viewer
from cadence.core.meeting_recorder import MeetingRecorder
from cadence.ui.widgets import (
    HomeFeedCard,
    ShortcutRecorderButton,
    SmoothToggleSwitch,
    StyledComboBox,
    StatCard,
    DictionaryRow,
    format_number_compact,
    highlight_matches,
)

HOME_MAX_CONTENT_WIDTH = 1120
PAGE_MAX_CONTENT_WIDTH = 960


def _dynamic_side_margin(page_width: int, max_content_width: int) -> int:
    """Side margin that centers ``max_content_width`` inside a full-width page.

    Never below 36px — at desktop widths the content keeps its full width and the
    page simply gains symmetric whitespace (no stretch squeezing)."""
    if page_width <= 0:
        return 36
    return max(36, (page_width - max_content_width) // 2)


def _configure_scroll_area(area: QScrollArea) -> QScrollArea:
    """Every scrollable panel: resizable widget, as-needed bars, smooth wheel steps."""
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    bar = area.verticalScrollBar()
    bar.setSingleStep(48)
    bar.setPageStep(240)
    return area


def _wrap_centered(page: QWidget, inner: QWidget) -> QWidget:  # pragma: no cover - legacy shim
    """Deprecated: dynamic resizeEvent margins replaced stretch-centering (it squeezed pages)."""
    inner.setObjectName("CenteredContent")
    page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    inner.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    outer = QHBoxLayout(page)
    outer.setContentsMargins(36, 28, 36, 28)
    outer.setSpacing(0)
    outer.addWidget(inner)
    return inner


# ----------------------------------------------------------------------
# Model download worker
# ----------------------------------------------------------------------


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


class _UiRelay(QObject):
    """Delivers worker signals on the UI thread.

    PySide6 runs a plain closure connected with QueuedConnection on the *emitting* thread, so
    download callbacks touched widgets from background threads: progress never painted and Qt
    crashed (Qt6Gui.dll access violation) when the finished callback rebuilt the page. Slots that
    are bound methods of this UI-thread QObject are queued to the UI thread correctly.
    """

    def __init__(self, on_progress, on_finished, parent: QObject) -> None:
        super().__init__(parent)
        self._on_progress = on_progress
        self._on_finished = on_finished

    @Slot(int, int, float)
    def relay_progress(self, downloaded: int, total: int, eta: float) -> None:
        self._on_progress(downloaded, total, eta)

    @Slot(bool, str)
    def relay_finished(self, ok: bool, msg: str) -> None:
        self._on_finished(ok, msg)
        self.deleteLater()


class GpuDownloadWorker(QObject):
    """Runs the GPU pack download off the UI thread (same pattern as ModelDownloadWorker)."""

    progress = Signal(int, int, float)  # bytes, total, eta
    finished = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        from cadence.core import gpu

        try:
            ok, msg = gpu.download_gpu_pack(
                lambda d, t, eta: self.progress.emit(d, t, eta),
                lambda: self._cancelled,
            )
        except Exception as exc:  # pragma: no cover - network edge cases
            ok, msg = False, f"GPU pack download failed: {exc}"
        self.finished.emit(ok, msg)


class MainWindow(QMainWindow):
    """Editorial, high-craft Warm Cream workspace for Cadence."""

    theme_changed = Signal(ThemeMode)
    engine_ready = Signal()  # emitted after a new model is installed/activated
    summary_ready = Signal(object)
    meeting_progress = Signal(int, int, str)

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
        self.setMinimumSize(1020, 680)
        self.summary_ready.connect(self._on_summary_ready)
        self.meeting_progress.connect(self._on_meeting_progress)

        self.db = db
        self._controller = None
        self._on_retry = on_retry
        self._on_history_changed = on_history_changed
        self._on_dictionary_changed = on_dictionary_changed
        self._on_open_window = on_open_window

        self._dynamic_pages: list = []
        # Per-tab cache: only re-render a page when its data actually changed.
        self._page_dirty: dict[str, bool] = {"home": True, "meetings": True, "dictionary": True}
        self._settings_dialog: SettingsDialog | None = None
        self._nav_buttons: list[QPushButton] = []
        self._active_index = 0
        self._banner: QFrame | None = None
        self._shortcut_buttons: dict[str, list[ShortcutRecorderButton]] = {}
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
        self._on_retry = controller.retry_transcription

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
        self._apply_dynamic_margins()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            QTimer.singleShot(0, self._apply_dynamic_margins)  # one relayout after restore

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_dynamic_margins()
        QTimer.singleShot(0, self._apply_dynamic_margins)

    # ---- dynamic page margins (full-width pages, centered by margins) -----------

    def _register_dynamic_page(self, page: QWidget, layout, max_content_width: int) -> None:
        page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        pages = getattr(self, "_dynamic_pages", None)
        if pages is None:
            pages = self._dynamic_pages = []
        pages.append((page, layout, max_content_width))
        side = _dynamic_side_margin(page.width(), max_content_width)
        layout.setContentsMargins(side, 28, side, 28)

    def _apply_dynamic_margins(self) -> None:
        # Minimizing makes Windows send a tiny resize; relaying every page out at that width (and again on
        # restore) is the visible "everything shifts" effect. Leave the layout alone while minimized.
        if self.isMinimized() or self.width() < 400:
            return
        for page, layout, max_content_width in getattr(self, "_dynamic_pages", []):
            side = _dynamic_side_margin(page.width(), max_content_width)
            margins = layout.contentsMargins()
            if margins.left() != side or margins.right() != side or margins.top() != 28 or margins.bottom() != 28:
                layout.setContentsMargins(side, 28, side, 28)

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
                app.setStyleSheet(build_stylesheet(mode, self.db.get_setting("ui_design", "refined")))
                apply_tooltip_palette(mode)
                self._style_meeting_viewers(mode)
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

    def refresh_greeting(self) -> None:
        """Re-read the saved display name from the DB (startup + every history refresh)."""
        try:
            name = self.db.get_setting("user_name", "").strip()
        except Exception:  # noqa: BLE001 - greeting must never break the feed
            return
        self.update_greeting(name)

    def refresh_stats(self) -> None:
        """Live Home counters: stored lifetime stats, self-healed from rows when zero."""
        if not hasattr(self, "_stat_cards"):
            return
        stats = self.db.get_lifetime_stats()
        if stats.total_words <= 0:
            stats = self.db.recalculate_lifetime_stats()
        self._stat_cards["total words"].set_value(format_number_compact(int(stats.total_words)))
        self._stat_cards["wpm"].set_value(format_number_compact(int(stats.avg_wpm)))
        self._stat_cards["day streak"].set_value(format_number_compact(int(stats.day_streak)))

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
            (IconName.MEETINGS, "Meetings", 1),
            (IconName.DICTIONARY, "Dictionary", 2),
            (IconName.MODELS, "Models", 3),
            (IconName.SHORTCUTS, "Shortcuts", 4),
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
        settings_btn = self._create_nav_button(IconName.SETTINGS, "Settings", 5)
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
        self._page_meetings = self._build_meetings_page()
        self._page_dictionary = self._build_dictionary_page()
        self._page_models = QWidget()
        self._page_models.setObjectName("ModelsPage")
        ml = QVBoxLayout(self._page_models)
        ml.setSpacing(16)
        self._register_dynamic_page(self._page_models, ml, PAGE_MAX_CONTENT_WIDTH)
        self._models_layout = ml
        self._page_shortcuts = self._build_shortcuts_page()
        for page in (self._page_home, self._page_meetings, self._page_dictionary, self._page_models, self._page_shortcuts):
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
        "whisper_large_v3_turbo": "Whisper Large V3 Turbo",
        "whisper_large_v3_turbo_gpu": "Whisper Large V3 Turbo · GPU",
    }

    def _active_model_name(self) -> str:
        active_id = self.db.get_all_settings().get("asr_model_id", "")
        downloaded = downloaded_models()
        if not downloaded:
            return "No model installed"
        spec = next((m for m in downloaded if m.id == active_id), downloaded[0])
        return self._MODEL_SHORT_NAMES.get(spec.id, spec.name)

    def update_engine_status(self, last_engine: str | None = None) -> None:
        """Refresh the sidebar pill and Engine Status with the engine that is really active.

        ``last_engine`` is what transcribed the latest dictation (e.g. a local fallback
        after a Groq 429); it is remembered until the next update.
        """
        if last_engine is not None:
            self._last_engine = last_engine
        settings = self.db.get_all_settings()
        cloud = effective_asr_provider(settings) == "cloud"
        label = readiness_label()
        is_gpu = gpu_ready()
        engine = active_engine_label(settings)
        if cloud:
            self._gpu_label.setText("Cloud · Groq Whisper")
            self._gpu_label.setToolTip(f"Active Transcription: {engine}\nThe local model ({self._active_model_name()}) is used only if Groq is offline or rate-limited.")
        else:
            self._gpu_label.setText(f"Local · {label}")
            self._gpu_label.setToolTip(
                "CUDAExecutionProvider active" if is_gpu else "Running on CPU (CPUExecutionProvider)"
            )
        self._gpu_dot.setProperty("gpu", "true" if (is_gpu or cloud) else "false")
        self._gpu_dot.style().unpolish(self._gpu_dot)
        self._gpu_dot.style().polish(self._gpu_dot)
        name = self._active_model_name()
        if cloud:
            text = f"Active Transcription: {engine}"
            if name != "No model installed":
                text += f"\nFallback: {name} · {label}"
        elif name == "No model installed":
            text = "No model installed — download one in Models, or add a Groq key in Settings"
        else:
            text = f"Active Transcription: {engine} · {name} · {label}"
        last = getattr(self, "_last_engine", "")
        if last and "fallback" in last.lower():
            text += f"\nLast dictation fell back to {name} (Groq offline or rate-limited)"
        self._engine_status.setText(text)

    def _create_nav_button(self, icon_name: IconName, label: str, index: int) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("NavButton")
        btn.setCheckable(True)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setProperty("index", index)
        lay = QHBoxLayout(btn)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)
        icon = nav_icon(icon_name, crisp_ink)
        icon.setFixedSize(18, 18)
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

    _PAGE_NAMES = {0: "home", 1: "meetings", 2: "dictionary"}

    def _mark_page_dirty(self, *names: str) -> None:
        for name in names:
            self._page_dirty[name] = True

    def _refresh_page(self, name: str) -> None:
        if name == "home":
            self.refresh_history()
        elif name == "meetings":
            self.refresh_meetings()
        elif name == "dictionary":
            self.refresh_dictionary()

    def _switch_page(self, index: int) -> None:
        """Instant tab switch: setCurrentIndex, then re-render only if the tab is dirty."""
        self._set_active_nav(index)
        self.stack.setCurrentIndex(index)
        self._apply_dynamic_margins()
        QTimer.singleShot(0, self._apply_dynamic_margins)
        name = self._PAGE_NAMES.get(index)
        if name is not None and self._page_dirty.get(name, True):
            self._refresh_page(name)

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _build_home_page(self) -> QWidget:
        """Build the exact 2-column Home layout per spec."""
        page = QWidget()
        page.setObjectName("HomePage")
        outer = QHBoxLayout(page)
        outer.setSpacing(24)
        self._register_dynamic_page(page, outer, HOME_MAX_CONTENT_WIDTH)
        self._home_layout = outer
        self._home_page = page

        # ========== LEFT COLUMN (feed, stretch=1 — never squeezed) ==========
        left_col = QWidget()
        left_col.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        left_col.setMinimumWidth(380)
        self._home_left_column = left_col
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
        self._search_count_lbl = QLabel("")
        self._search_count_lbl.setObjectName("SearchMatchCount")
        header_row.addWidget(self._search_count_lbl)
        self._search_input = QLineEdit()
        self._search_input.setObjectName("HomeSearch")
        self._search_input.setPlaceholderText("Search transcripts…")
        self._search_input.setClearButtonEnabled(True)
        # Fluid width: fixed 280px overflowed the feed column (and slid under the
        # stats rail) at restored window sizes. Expanding with a modest minimum.
        self._search_input.setMinimumWidth(150)
        self._search_input.setMaximumWidth(320)
        self._search_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._search_input.textChanged.connect(self.refresh_history)
        header_row.addWidget(self._search_input)
        left_layout.addLayout(header_row)

        # Unified white card with dictation rows
        self._feed_card = QFrame()
        self._feed_card.setObjectName("FeedCard")
        fl = QVBoxLayout(self._feed_card)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(0)

        self._feed_area = _configure_scroll_area(QScrollArea())
        self._feed_area.setObjectName("HomeScrollArea")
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
        bt = QLabel("Ready to dictate! Hold Ctrl+Shift+Space (or tap Ctrl+2) anywhere on Windows. You can customize your shortcuts anytime in Settings.")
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

        # ========== RIGHT COLUMN (230px fixed rail, beside the feed) ==========
        right_col = QWidget()
        right_col.setFixedWidth(230)
        self._home_stats_column = right_col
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

        self._stat_cards: dict[str, StatCard] = {}
        for title, value in stat_cards_data:
            card = StatCard(title, value)
            self._stat_cards[title] = card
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
        self._engine_status = QLabel("")
        self._engine_status.setObjectName("EngineStatusLabel")
        self._engine_status.setWordWrap(True)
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
        # setParent(None) first: a widget that is only deleteLater()-ed stays visible and paints over the
        # new rows until the event loop runs (the garbled, overlapping Home list after Skip / Recover).
        self._clear_layout(self._feed_layout)

        query = self._search_input.text() if hasattr(self, "_search_input") else ""
        entries = self.db.list_transcriptions(search=query)
        match_count = 0
        for entry in entries:
            if query.strip() and entry.display_text:
                match_count += highlight_matches(entry.display_text, query)[1]
            card = HomeFeedCard(
                entry,
                on_copy=self._on_copy,
                on_retry=self._on_retry,
                on_delete=self._on_delete,
                on_play=self._on_play_wav,
                on_toast=self.show_toast,
                highlight_query=query,
            )
            self._feed_layout.addWidget(card)
            self._feed_layout.addWidget(_divider())
        self._feed_layout.addStretch()
        self._update_search_count(query, match_count, home=True)
        self.refresh_stats()
        self.refresh_greeting()
        log.info("home feed refreshed: %d rows visible", len(entries))
        self._page_dirty["home"] = False

    def _update_search_count(self, query: str, count: int, home: bool) -> None:
        label = getattr(self, "_search_count_lbl" if home else "_dict_search_count_lbl", None)
        if label is None:
            return
        if not query.strip():
            label.setText("")
        elif count == 1:
            label.setText("1 match")
        else:
            label.setText(f"{count} matches")

    def _on_copy(self, text: str) -> None:
        copy_to_clipboard(text)
        self.show_toast("Copied to clipboard")

    def _on_delete(self, entry_id: int) -> None:
        self.db.delete_transcription(entry_id)
        self.refresh_history()

    # ------------------------------------------------------------------
    # Dictionary page
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Meetings page (100% local recording + notes)
    # ------------------------------------------------------------------

    def _build_meetings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("MeetingsPage")
        layout = QVBoxLayout(page)
        layout.setSpacing(14)
        self._register_dynamic_page(page, layout, HOME_MAX_CONTENT_WIDTH)
        self._meetings_layout = layout
        self._meeting_id: int | None = None
        self._meeting_recorder = None
        self._meeting_thread = None
        self._meeting_result: dict | None = None

        layout.addWidget(_section_label("MEETINGS"))

        controls = QHBoxLayout()
        controls.setSpacing(10)
        self._meeting_title_input = QLineEdit()
        self._meeting_title_input.setObjectName("MeetingTitleInput")
        self._meeting_title_input.setPlaceholderText("Meeting title (optional)…")
        self._meeting_title_input.returnPressed.connect(self._start_meeting)
        controls.addWidget(self._meeting_title_input, 1)
        self._meeting_timer_lbl = QLabel("00:00:00")
        self._meeting_timer_lbl.setObjectName("MeetingTimer")
        controls.addWidget(self._meeting_timer_lbl)
        self._meeting_start_btn = QPushButton("Start")
        self._meeting_start_btn.setObjectName("PrimaryButton")
        self._meeting_start_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._meeting_start_btn.clicked.connect(self._start_meeting)
        controls.addWidget(self._meeting_start_btn)
        self._meeting_pause_btn = QPushButton("Pause")
        self._meeting_pause_btn.setObjectName("SecondaryButton")
        self._meeting_pause_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._meeting_pause_btn.setEnabled(False)
        self._meeting_pause_btn.clicked.connect(self._toggle_meeting_pause)
        controls.addWidget(self._meeting_pause_btn)
        self._meeting_stop_btn = QPushButton("Stop")
        self._meeting_stop_btn.setObjectName("SecondaryButton")
        self._meeting_stop_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._meeting_stop_btn.setEnabled(False)
        self._meeting_stop_btn.clicked.connect(self._stop_meeting)
        controls.addWidget(self._meeting_stop_btn)
        layout.addLayout(controls)

        self._meeting_status_lbl = QLabel("Record mic + system audio locally. Nothing leaves this PC.")
        self._meeting_status_lbl.setObjectName("DialogSubtitle")
        layout.addWidget(self._meeting_status_lbl)
        self._meeting_bar = QProgressBar()
        self._meeting_bar.setRange(0, 100)
        self._meeting_bar.setTextVisible(False)
        self._meeting_bar.setFixedHeight(4)
        self._meeting_bar.setStyleSheet(
            "QProgressBar { background:#E7E2DA; border:none; border-radius:2px; }"
            "QProgressBar::chunk { background:#6366F1; border-radius:2px; }"
        )
        self._meeting_bar.hide()
        layout.addWidget(self._meeting_bar)

        list_scroll = _configure_scroll_area(QScrollArea())
        list_scroll.setObjectName("MeetingsScroll")
        list_viewport = QWidget()
        self._meetings_list = QVBoxLayout(list_viewport)
        self._meetings_list.setContentsMargins(0, 0, 4, 0)
        self._meetings_list.setSpacing(8)
        list_scroll.setWidget(list_viewport)
        layout.addWidget(list_scroll, 1)

        # Detail: Overview / Full Transcript tabs + actions
        detail_head = QHBoxLayout()
        detail_head.setSpacing(10)
        self._meeting_detail_title = QLabel("No meeting selected")
        self._meeting_detail_title.setObjectName("SectionLabel")
        detail_head.addWidget(self._meeting_detail_title)
        detail_head.addStretch()
        self._meeting_tab_buttons: dict[str, QPushButton] = {}
        for label, idx in (("Overview", 0), ("Full Transcript", 1)):
            btn = QPushButton(label)
            btn.setObjectName("ThemeBtn")
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(lambda _=False, i=idx: self._switch_meeting_tab(i))
            detail_head.addWidget(btn)
            self._meeting_tab_buttons[label] = btn
        layout.addLayout(detail_head)

        self._meeting_detail_stack = QStackedWidget()
        self._meeting_overview_edit = QTextEdit()
        self._meeting_overview_edit.setObjectName("MeetingOverview")
        self._meeting_overview_edit.setReadOnly(True)
        self._meeting_overview_edit.setPlaceholderText("Overview summary will appear here after transcription…")
        self._meeting_transcript_edit = QPlainTextEdit()
        self._meeting_transcript_edit.setObjectName("MeetingTranscript")
        self._meeting_transcript_edit.setReadOnly(True)
        self._meeting_transcript_edit.setPlaceholderText("Full transcript will appear here after transcription…")
        self._style_meeting_viewers()
        self._meeting_detail_stack.addWidget(self._meeting_overview_edit)
        self._meeting_detail_stack.addWidget(self._meeting_transcript_edit)
        layout.addWidget(self._meeting_detail_stack, 2)
        self._switch_meeting_tab(0)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        for label, handler in (
            ("Copy", self._copy_meeting_text),
            ("Regenerate Summary", self._regenerate_meeting_summary),
            ("Export Markdown", self._export_meeting_markdown),
            ("Delete", self._delete_selected_meeting),
        ):
            btn = QPushButton(label)
            btn.setObjectName("SecondaryButton")
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(handler)
            if label == "Regenerate Summary":
                self._regen_btn = btn
            actions.addWidget(btn)
        actions.addStretch()
        layout.addLayout(actions)

        self._meeting_timer = QTimer(self)
        self._meeting_timer.setInterval(250)
        self._meeting_timer.timeout.connect(self._tick_meeting_timer)
        self._meeting_poll = QTimer(self)
        self._meeting_poll.setInterval(400)
        self._meeting_poll.timeout.connect(self._poll_meeting_thread)
        return page

    def _switch_meeting_tab(self, index: int) -> None:
        if hasattr(self, "_meeting_detail_stack"):
            self._meeting_detail_stack.setCurrentIndex(index)
        for label, btn in getattr(self, "_meeting_tab_buttons", {}).items():
            active = (label == "Overview") == (index == 0)
            btn.setProperty("active", "true" if active else "false")
            btn.style().unpolish(btn); btn.style().polish(btn)

    def _tick_meeting_timer(self) -> None:
        if self._meeting_recorder is not None:
            self._meeting_timer_lbl.setText(self._meeting_recorder.elapsed_text())

    def _start_meeting(self) -> None:
        if self._meeting_recorder is not None and self._meeting_recorder.is_recording:
            return
        import time as _time

        title = self._meeting_title_input.text().strip() or _time.strftime("Meeting — %Y-%m-%d %H:%M")
        meeting_id = self.db.create_meeting(title)
        folder = get_meetings_dir() / str(meeting_id)
        self.db.update_meeting(meeting_id, folder=str(folder))
        settings = self.db.get_all_settings()
        dev_raw = settings.get("audio_device_index", "").strip()
        recorder = MeetingRecorder(
            meeting_id,
            meetings_root=get_meetings_dir(),
            device_index=int(dev_raw) if dev_raw.isdigit() else None,
            device_name=settings.get("audio_device_name", ""),
        )
        self._meeting_recorder = recorder
        self._meeting_id = meeting_id
        recorder.start()
        self._meeting_start_btn.setEnabled(False)
        self._meeting_pause_btn.setEnabled(True)
        self._meeting_pause_btn.setText("Pause")
        self._meeting_stop_btn.setEnabled(True)
        self._meeting_title_input.setEnabled(False)
        self._meeting_timer.start()
        self._meeting_status_lbl.setText(
            recorder.status_note or "Recording mic + system audio locally…"
        )
        self.refresh_meetings()
        self.show_toast("Meeting recording started")

    def _toggle_meeting_pause(self) -> None:
        recorder = self._meeting_recorder
        if recorder is None:
            return
        if recorder.is_recording:
            recorder.pause()
            self._meeting_pause_btn.setText("Resume")
            self._meeting_status_lbl.setText("Paused.")
        else:
            recorder.start()
            self._meeting_pause_btn.setText("Pause")
            self._meeting_status_lbl.setText(recorder.status_note or "Recording…")

    def _stop_meeting(self) -> None:
        recorder = self._meeting_recorder
        if recorder is None or self._meeting_id is None:
            return
        import time as _time

        chunks = recorder.stop()
        duration = int(recorder.elapsed_seconds())
        meeting_id = self._meeting_id
        self.db.update_meeting(meeting_id, status="processing", ended_at=_time.time(), duration_sec=duration)
        self._meeting_timer.stop()
        self._meeting_timer_lbl.setText(recorder.elapsed_text())
        self._meeting_start_btn.setEnabled(True)
        self._meeting_pause_btn.setEnabled(False)
        self._meeting_pause_btn.setText("Pause")
        self._meeting_stop_btn.setEnabled(False)
        self._meeting_title_input.setEnabled(True)
        self._meeting_status_lbl.setText(f"Stopped ({len(chunks)} chunk(s)) — transcribing locally…")
        self._finish_meeting_async(meeting_id, recorder.folder_path)

    def _finish_meeting_async(self, meeting_id: int, folder) -> None:
        from cadence.core.meeting_notes import transcribe_meeting

        settings = self.db.get_all_settings()
        transcriber = self._controller.transcriber if self._controller is not None else None
        cleaner = self._controller.cleaner if self._controller is not None else None

        self._meeting_started = 0.0

        def work() -> None:
            try:
                def progress(done: int, total: int, phase: str) -> None:
                    self.meeting_progress.emit(done, total, phase)

                overview, transcript = transcribe_meeting(
                    folder, settings, transcriber=transcriber, cleaner=cleaner, on_progress=progress
                )
                self._meeting_result = {"id": meeting_id, "overview": overview, "transcript": transcript}
            except Exception as exc:  # noqa: BLE001
                self._meeting_result = {"id": meeting_id, "overview": "", "transcript": "", "error": str(exc)}

        self._meeting_thread = threading.Thread(target=work, name="CadenceMeetingNotes", daemon=True)
        self._meeting_thread.start()
        self._meeting_poll.start()
        import time as _time
        self._meeting_started = _time.monotonic()
        self._meeting_bar.setValue(0)
        self._meeting_bar.show()

    def _on_meeting_progress(self, done: int, total: int, phase: str) -> None:
        import time as _time
        if phase == "summary":
            self._meeting_bar.setValue(100)
            self._meeting_status_lbl.setText("Generating summary...")
            return
        pct = int(100 * done / total) if total else 0
        elapsed = max(0.1, _time.monotonic() - getattr(self, "_meeting_started", _time.monotonic()))
        eta = int(elapsed / max(done, 1) * max(total - done, 0))
        unit = f"{eta // 60} min" if eta >= 60 else f"{eta} sec"
        self._meeting_bar.setValue(min(99, pct))
        self._meeting_bar.show()
        self._meeting_status_lbl.setText(f"Transcribing: {pct}% • ETA ~{unit} • Chunk {done}/{total}")

    def _poll_meeting_thread(self) -> None:
        if self._meeting_thread is None or self._meeting_thread.is_alive():
            return
        self._meeting_poll.stop()
        result = self._meeting_result or {}
        self._meeting_result = None
        meeting_id = result.get("id", self._meeting_id)
        if meeting_id is not None:
            self.db.update_meeting(
                meeting_id, status="failed" if result.get("error") else "completed",
                overview=result.get("overview", ""), transcript=result.get("transcript", ""),
            )
        self._meeting_status_lbl.setText(
            "Transcription failed — audio is saved locally." if result.get("error") else "Meeting ready."
        )
        if hasattr(self, "_meeting_bar"):
            self._meeting_bar.hide()
        if not result.get("error"):
            self.show_toast("Meeting transcribed")
        self.refresh_meetings()
        if meeting_id is not None:
            self._open_meeting(meeting_id)

    def refresh_meetings(self) -> None:
        if not hasattr(self, "_meetings_list"):
            return
        while self._meetings_list.count() > 0:
            item = self._meetings_list.takeAt(0)
            if item.widget():
                w = item.widget(); w.setParent(None); w.deleteLater()
        import time as _time

        for meeting in self.db.list_meetings():
            row = QFrame()
            row.setObjectName("MeetingRow")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(14, 10, 14, 10)
            rl.setSpacing(10)
            when = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(meeting.started_at))
            mins = meeting.duration_sec // 60
            label = QLabel(f"{meeting.title or 'Untitled'}  ·  {when}  ·  {mins} min  ·  {meeting.status}")
            label.setObjectName("DictWord")
            rl.addWidget(label, 1)
            open_btn = QPushButton("Open")
            open_btn.setObjectName("SecondaryButton")
            open_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            open_btn.clicked.connect(lambda _=False, mid=meeting.id: self._open_meeting(mid))
            rl.addWidget(open_btn)
            del_btn = QPushButton("Delete")
            del_btn.setObjectName("SecondaryButton")
            del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            del_btn.clicked.connect(lambda _=False, mid=meeting.id: self._confirm_delete_meeting(mid))
            rl.addWidget(del_btn)
            self._meetings_list.addWidget(row)
        self._meetings_list.addStretch()
        self._page_dirty["meetings"] = False

    def _open_meeting(self, meeting_id: int) -> None:
        meeting = self.db.get_meeting(meeting_id)
        if meeting is None:
            return
        self._meeting_id = meeting_id
        self._meeting_detail_title.setText(meeting.title or "Untitled Meeting")
        self._show_meeting_overview(meeting.overview)
        self._meeting_transcript_edit.setPlainText(meeting.transcript)
        self._switch_meeting_tab(0)

    def _selected_meeting(self):
        return self.db.get_meeting(self._meeting_id) if self._meeting_id else None

    def _copy_meeting_text(self) -> None:
        text = (self._meeting_transcript_edit.toPlainText() if self._meeting_detail_stack.currentIndex() == 1
                else getattr(self, "_meeting_overview_raw", "") or self._meeting_overview_edit.toPlainText())
        if text.strip():
            copy_to_clipboard(text)
            self.show_toast("Copied to clipboard")

    def _regenerate_meeting_summary(self) -> None:
        meeting = self._selected_meeting()
        if meeting is None or not meeting.transcript.strip():
            self.show_toast("No transcript to summarise yet")
            return
        if getattr(self, "_summary_thread", None) is not None and self._summary_thread.is_alive():
            return
        from cadence.core.meeting_notes import generate_overview

        btn = self._regen_btn
        btn.setEnabled(False)
        btn.setText("Summarizing...")
        meeting_id = meeting.id
        transcript = meeting.transcript
        settings = self.db.get_all_settings()
        cleaner = self._controller.cleaner if self._controller is not None else None

        def work() -> None:
            try:
                overview = generate_overview(transcript, settings, cleaner=cleaner)
                self.summary_ready.emit({"ok": True, "id": meeting_id, "overview": overview})
            except Exception as exc:  # noqa: BLE001
                self.summary_ready.emit({"ok": False, "id": meeting_id, "error": str(exc)})

        self._summary_thread = threading.Thread(target=work, name="CadenceSummary", daemon=True)
        self._summary_thread.start()

    def _on_summary_ready(self, result: object) -> None:
        btn = getattr(self, "_regen_btn", None)
        if btn is not None:
            btn.setEnabled(True)
            btn.setText("Regenerate Summary")
        if not isinstance(result, dict) or not result.get("ok"):
            self.show_toast(str((result or {}).get("error") or "Summary failed"))
            return
        overview = str(result.get("overview") or "")
        meeting_id = result.get("id")
        if meeting_id is not None:
            self.db.update_meeting(meeting_id, overview=overview)
        if self._meeting_id == meeting_id:
            self._show_meeting_overview(overview)
            self._switch_meeting_tab(0)
        first = overview.splitlines()[0] if overview else ""
        self.show_toast(first if first.startswith("Summary unavailable:") else "Summary updated")

    def _export_meeting_markdown(self) -> None:
        meeting = self._selected_meeting()
        if meeting is None:
            self.show_toast("Select a meeting first")
            return
        from cadence.core.meeting_notes import meeting_to_markdown

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Meeting Markdown", f"{(meeting.title or 'meeting').replace(' ', '_')}.md", "Markdown (*.md)"
        )
        if path:
            Path(path).write_text(
                meeting_to_markdown(meeting.title, meeting.overview, meeting.transcript), encoding="utf-8"
            )
            self.show_toast("Meeting exported")

    def _confirm_delete_meeting(self, meeting_id: int) -> None:
        self._meeting_id = meeting_id
        if QMessageBox.question(self, "Delete meeting", "Delete this meeting and its audio?") != QMessageBox.StandardButton.Yes:
            return
        self._delete_selected_meeting()

    def _delete_selected_meeting(self) -> None:
        meeting = self._selected_meeting()
        if meeting is None:
            return
        import shutil

        if meeting.folder:
            shutil.rmtree(meeting.folder, ignore_errors=True)
        self.db.delete_meeting(meeting.id)
        self._meeting_id = None
        self._meeting_detail_title.setText("No meeting selected")
        self._meeting_overview_edit.clear()
        self._meeting_transcript_edit.clear()
        self.refresh_meetings()
        self.show_toast("Meeting deleted")

    def _build_dictionary_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("DictionaryPage")
        layout = QVBoxLayout(page)
        layout.setSpacing(16)
        self._register_dynamic_page(page, layout, PAGE_MAX_CONTENT_WIDTH)
        self._dictionary_layout = layout
        layout.addWidget(_section_label("DICTIONARY"))

        # Built-in brain stays loaded in cleaner.py / Whisper hints. No tab for it.
        self._dict_tab_buttons: dict[str, QPushButton] = {}
        self._dict_tab = "mine"
        self._dict_search = QLineEdit()
        self._dict_search.setObjectName("DictionarySearch")
        self._dict_search.setPlaceholderText("Search dictionary…")
        self._dict_search.textChanged.connect(self.refresh_dictionary)
        self._dict_search_count_lbl = QLabel("")
        self._dict_search_count_lbl.setObjectName("DictSearchMatchCount")
        search_row = QHBoxLayout()
        search_row.setSpacing(10)
        search_row.addWidget(self._dict_search, 1)
        search_row.addWidget(self._dict_search_count_lbl)
        layout.addLayout(search_row)

        # Two Wispr-style add modes: a plain vocabulary term, or a heard -> write-as rule.
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        self._dict_add_mode = "single"
        self._dict_mode_buttons: dict[str, QPushButton] = {}
        for label, value in (("Single Word", "single"), ("Correct a Spelling", "spelling")):
            btn = QPushButton(label)
            btn.setObjectName("ThemeBtn")
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(lambda _=False, v=value: self._set_dict_add_mode(v))
            mode_row.addWidget(btn)
            self._dict_mode_buttons[value] = btn
        mode_row.addStretch()
        layout.addLayout(mode_row)

        self._dict_rule_row = QWidget()
        rule_l = QHBoxLayout(self._dict_rule_row)
        rule_l.setContentsMargins(0, 0, 0, 0)
        rule_l.setSpacing(8)
        self._dict_heard_input = QLineEdit()
        self._dict_heard_input.setObjectName("DictionaryHeardInput")
        self._dict_heard_input.setPlaceholderText("When heard: open mouse bot")
        self._dict_heard_input.returnPressed.connect(self._add_dictionary_word)
        rule_l.addWidget(self._dict_heard_input, 1)
        arrow = QLabel("→")
        arrow.setObjectName("DialogSubtitle")
        rule_l.addWidget(arrow)
        self._dict_write_input = QLineEdit()
        self._dict_write_input.setObjectName("DictionaryWriteAsInput")
        self._dict_write_input.setPlaceholderText("Write as: OpenMausBot")
        self._dict_write_input.returnPressed.connect(self._add_dictionary_word)
        rule_l.addWidget(self._dict_write_input, 1)
        self._dict_rule_row.setVisible(False)

        # One line: [one box] or [heard -> write as boxes], then Add and Import (like Wispr).
        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self._dict_input = QLineEdit()
        self._dict_input.setObjectName("DictionaryAddInput")
        self._dict_input.setPlaceholderText("Add a word or term…")
        self._dict_input.returnPressed.connect(self._add_dictionary_word)
        add_row.addWidget(self._dict_input, 1)
        add_row.addWidget(self._dict_rule_row, 1)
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

        ask_row = QHBoxLayout()
        ask_row.addWidget(QLabel("Ask before saving new words"))
        ask_row.addStretch()
        self._ask_words_toggle = SmoothToggleSwitch(
            self.db.get_setting("ask_before_saving_words", "true").lower() == "true"
        )
        self._ask_words_toggle.toggled.connect(
            lambda on: self.db.set_setting("ask_before_saving_words", "true" if on else "false")
        )
        ask_row.addWidget(self._ask_words_toggle)
        layout.addLayout(ask_row)

        tip = QLabel(
            "Tip: Import custom words or phrases from .txt, .csv, .json, or .srt files."
        )
        tip.setObjectName("DialogSubtitle")
        tip.setWordWrap(False)
        layout.addWidget(tip)

        scroll = _configure_scroll_area(QScrollArea())
        scroll.setObjectName("DictionaryScroll")
        viewport = QWidget()
        viewport.setObjectName("DictionaryViewport")
        self._dict_list = QVBoxLayout(viewport)
        self._dict_list.setContentsMargins(0, 0, 4, 0)
        self._dict_list.setSpacing(0)
        scroll.setWidget(viewport)
        layout.addWidget(scroll, 1)
        self._set_dict_add_mode("single")  # highlight the active mode button from the start
        self.refresh_dictionary()
        return page

    def _set_dict_add_mode(self, mode: str) -> None:
        self._dict_add_mode = "spelling" if mode == "spelling" else "single"
        for value, btn in getattr(self, "_dict_mode_buttons", {}).items():
            btn.setProperty("active", "true" if value == self._dict_add_mode else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if hasattr(self, "_dict_rule_row"):
            self._dict_rule_row.setVisible(self._dict_add_mode == "spelling")
        if hasattr(self, "_dict_input"):
            self._dict_input.setVisible(self._dict_add_mode == "single")
            self._dict_input.setPlaceholderText("Add a word or term… (or type heard -> write as)")

    def _add_dictionary_word(self) -> None:
        """Insert the typed term or heard -> write-as rule, clear, refresh, mirror notes."""
        if not hasattr(self, "_dict_input"):
            return
        if getattr(self, "_dict_add_mode", "single") == "spelling":
            heard = self._dict_heard_input.text().strip()
            written = self._dict_write_input.text().strip()
            if not heard or not written:
                self.show_toast("Enter both 'When heard' and 'Write as'")
                return
            text = f"{heard} -> {written}"
        else:
            text = self._dict_input.text().strip()
            if not text:
                return
            if "->" in text:
                heard, _, written = text.partition("->")
                if not heard.strip() or not written.strip():
                    self.show_toast("Use 'heard -> write as' with both sides filled")
                    return
        self.db.add_dictionary_word(text, category="manual")
        self.db._sync_dictionary_notes()  # human-readable mirror in %APPDATA%\Cadence
        self._dict_input.clear()
        if hasattr(self, "_dict_heard_input"):
            self._dict_heard_input.clear()
            self._dict_write_input.clear()
        self.refresh_dictionary()
        self._on_dictionary_changed()
        self.show_toast(f"Saved to dictionary: {text}")

    def _import_dictionary(self) -> None:
        """Open the dictionary import dialog from the main Dictionary page."""
        from cadence.ui.widgets import DictionaryImportDialog

        dialog = DictionaryImportDialog(self)
        if dialog.exec():
            words = dialog.get_words()
            for word in words:
                self.db.add_dictionary_word(word, category="manual")
            self.refresh_dictionary()
            self._on_dictionary_changed()
            self.show_toast(f"Imported {len(words)} word(s) to dictionary")

    def _pin_dictionary_word(self, word_id: int) -> None:
        pinned = self.db.toggle_pin_dictionary_word(word_id)
        self.refresh_dictionary()
        self._on_dictionary_changed()
        self.show_toast("Pinned to the top" if pinned else "Unpinned")

    def _edit_dictionary_word(self, word_id: int, new_word: str) -> str | None:
        """Save an inline dictionary edit: DB + notes mirror, UI refresh, hints via _on_dictionary_changed."""
        error = self.db.update_dictionary_word(word_id, new_word)
        if error:
            return error
        self.refresh_dictionary()
        self._on_dictionary_changed()
        self.show_toast("Word updated")
        return None

    def _delete_dictionary_word(self, word_id: int) -> None:
        self.db.delete_dictionary_word(word_id)
        self.refresh_dictionary()
        self._on_dictionary_changed()
        self.show_toast("Removed from dictionary")

    def _refresh_brain_list(self) -> None:
        """Read-only view of the built-in terms, grouped and searchable."""
        from cadence.core.database import _starter_data

        while self._dict_list.count() > 0:
            item = self._dict_list.takeAt(0)
            if item.widget():
                widget = item.widget()
                widget.setParent(None)
                widget.deleteLater()
        query = self._dict_search.text().strip().lower() if hasattr(self, "_dict_search") else ""
        data = _starter_data()
        names = {
            "ai_and_coding": "AI, coding, devops & cloud",
            "design_and_video": "Design, UI/UX & video editing",
            "business_finance_india": "Business, startups, marketing & India finance",
            "hardware_and_apps": "Hardware, platforms & apps",
            "hinglish_and_phrases": "Roman Hinglish lexicon & everyday phrases",
        }
        shown = 0
        for key, terms in data.get("terms", {}).items():
            matches = [t for t in terms if not query or query in t.lower()]
            if not matches:
                continue
            header = QLabel(f"{names.get(key, key)}  ·  {len(matches)}")
            header.setObjectName("SectionLabel")
            self._dict_list.addWidget(header)
            for term in matches:
                row = QLabel(term)
                row.setObjectName("DictWord")
                if query:
                    row.setTextFormat(Qt.TextFormat.RichText)
                    row.setText(highlight_matches(term, query)[0])
                self._dict_list.addWidget(row)
                shown += 1
        corrections = data.get("phonetic_corrections", {})
        if corrections and not query:
            header = QLabel(f"Built-in corrections  ·  {len(corrections)}")
            header.setObjectName("SectionLabel")
            self._dict_list.addWidget(header)
            for heard, fixed in corrections.items():
                row = QLabel(f"{heard}  →  {fixed}")
                row.setObjectName("DictWord")
                self._dict_list.addWidget(row)
        if shown == 0 and not query:
            empty = QLabel("No built-in terms found.")
            empty.setObjectName("DialogSubtitle")
            self._dict_list.addWidget(empty)
        self._dict_list.addStretch()
        brain_matches = 0
        if query:
            for terms in data.get("terms", {}).values():
                for term in terms:
                    if query in term.lower():
                        brain_matches += highlight_matches(term, query)[1]
        self._update_search_count(query, brain_matches, home=False)

    def _style_meeting_viewers(self, mode=None) -> None:
        for widget in (getattr(self, "_meeting_overview_edit", None), getattr(self, "_meeting_transcript_edit", None)):
            if widget is not None:
                style_meeting_viewer(widget, mode)
        if getattr(self, "_meeting_overview_raw", "").strip():
            self._show_meeting_overview(self._meeting_overview_raw)

    def _show_meeting_overview(self, text: str) -> None:
        from cadence.core.meeting_notes import overview_to_html
        from cadence.ui.theme import meeting_viewer_colors

        self._meeting_overview_raw = text or ""
        _bg, fg, _border = meeting_viewer_colors()
        body = overview_to_html(text)
        self._meeting_overview_edit.setHtml(
            f"<div style='color:{fg}; font-size:10.5pt; line-height:1.45'>{body}</div>"
        )

    def _set_dict_tab(self, tab: str) -> None:
        self._dict_tab = tab
        for value, btn in self._dict_tab_buttons.items():
            btn.setProperty("active", "true" if value == tab else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        mine = tab == "mine"
        for widget in (getattr(self, "_dict_add_btn", None), getattr(self, "_dict_import_btn", None),
                       getattr(self, "_dict_input", None), getattr(self, "_ask_words_toggle", None)):
            if widget is not None:
                widget.setVisible(mine)
        self.refresh_dictionary()

    def refresh_dictionary(self) -> None:
        if not hasattr(self, "_dict_list"):
            return
        while self._dict_list.count() > 0:
            item = self._dict_list.takeAt(0)
            if item.widget():
                widget = item.widget()
                widget.setParent(None)
                widget.deleteLater()
        query = self._dict_search.text() if hasattr(self, "_dict_search") else ""
        words = self.db.list_dictionary(search=query)
        match_count = 0
        for word in words:
            if query.strip():
                match_count += highlight_matches(word.word, query)[1]
            row = DictionaryRow(
                word,
                on_pin=self._pin_dictionary_word,
                on_delete=self._delete_dictionary_word,
                on_edit=self._edit_dictionary_word,
                highlight_query=query,
            )
            row.setObjectName("DictionaryRow")
            self._dict_list.addWidget(row)
        self._dict_list.addStretch()
        self._update_search_count(query, match_count, home=False)
        self._page_dirty["dictionary"] = False

    # ---- live shortcut recording (shared by this page and Settings) ----------

    def _set_hotkeys_suspended(self, suspended: bool) -> None:
        controller = getattr(self, "_controller", None)
        if controller is not None and hasattr(controller, "set_hotkeys_suspended"):
            controller.set_hotkeys_suspended(suspended)
        elif controller is not None and getattr(controller, "hotkeys", None) is not None:
            controller.hotkeys.set_suspended(suspended)

    def _make_shortcut_recorder(self, key: str, spec: str) -> ShortcutRecorderButton:
        from cadence.core.hotkeys import validate_shortcut

        btn = ShortcutRecorderButton(
            spec,
            allow_escape=(key == "hotkey_cancel"),
            validator=lambda new_spec, k=key: validate_shortcut(k, new_spec, self.db.get_all_settings()),
            on_capture_started=lambda: self._set_hotkeys_suspended(True),
            on_capture_stopped=lambda: self._set_hotkeys_suspended(False),
        )
        btn.shortcut_changed.connect(lambda new_spec, k=key: self.apply_shortcut(k, new_spec))
        btn.shortcut_rejected.connect(lambda msg: self.show_toast(msg))
        self._shortcut_buttons.setdefault(key, []).append(btn)
        return btn

    def apply_shortcut(self, key: str, spec: str) -> None:
        """Persist a shortcut, live-reload the global hook, sync every recorder copy."""
        from cadence.core.hotkeys import normalize_shortcut

        normalized = normalize_shortcut(spec) or spec
        self.db.set_setting(key, normalized)
        if self._controller is not None and hasattr(self._controller, "reload_hotkeys"):
            self._controller.reload_hotkeys()
        elif self._controller is not None and getattr(self._controller, "hotkeys", None) is not None:
            self._controller.hotkeys.update_bindings(
                {key.replace("hotkey_", ""): normalized}
            )
        for btn in self._shortcut_buttons.get(key, []):
            btn.set_shortcut(normalized)
        dialog = getattr(self, "_settings_dialog", None)
        if dialog is not None and hasattr(dialog, "_sync_shortcut"):
            dialog._sync_shortcut(key, normalized)
        self.show_toast("Shortcut updated")

    def reset_shortcuts(self) -> None:
        from cadence.config import DEFAULT_SETTINGS

        for key in ("hotkey_hold", "hotkey_toggle", "hotkey_cancel", "hotkey_copy_last", "hotkey_open_app"):
            self.db.set_setting(key, DEFAULT_SETTINGS[key])
        if self._controller is not None and hasattr(self._controller, "reload_hotkeys"):
            self._controller.reload_hotkeys()
        for key, buttons in self._shortcut_buttons.items():
            for btn in buttons:
                btn.set_shortcut(DEFAULT_SETTINGS[key])
        dialog = getattr(self, "_settings_dialog", None)
        if dialog is not None and hasattr(dialog, "_sync_all_shortcuts"):
            dialog._sync_all_shortcuts()
        self.show_toast("Shortcuts reset to defaults")

    def _shortcut_rows_layout(self, layout: QVBoxLayout) -> None:
        from cadence.core.hotkeys import SHORTCUT_ACTIONS

        s = self.db.get_all_settings()
        for key, label in SHORTCUT_ACTIONS:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addStretch()
            row.addWidget(self._make_shortcut_recorder(key, s.get(key, "")))
            layout.addLayout(row)
            line = QFrame()
            line.setFixedHeight(1)
            line.setObjectName("FeedDivider")
            layout.addWidget(line)

    def _build_shortcuts_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("ShortcutsPage")
        outer = QVBoxLayout(page)
        outer.setSpacing(16)
        self._register_dynamic_page(page, outer, PAGE_MAX_CONTENT_WIDTH)
        self._shortcuts_layout = outer
        outer.addWidget(_section_label("GLOBAL SHORTCUTS"))
        scroll = _configure_scroll_area(QScrollArea())
        scroll.setObjectName("ShortcutsScroll")
        viewport = QWidget()
        layout = QVBoxLayout(viewport)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self._shortcut_rows_layout(layout)
        layout.addStretch()
        scroll.setWidget(viewport)
        outer.addWidget(scroll, 1)
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.setObjectName("SecondaryButton")
        reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        reset_btn.clicked.connect(self.reset_shortcuts)
        outer.addWidget(reset_btn)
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

        scroll = _configure_scroll_area(QScrollArea())
        scroll.setObjectName("ModelsScroll")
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
        self._build_gpu_card(layout)

    def _build_gpu_card(self, layout) -> None:
        """Optional NVIDIA CUDA pack, shown under the model list in the same Models page."""
        from cadence.core import gpu

        card = QFrame()
        card.setObjectName("GpuCard")  # styled with ModelCard, but not counted as a model
        cl = QHBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(14)

        info = QVBoxLayout()
        info.setSpacing(2)
        title = QLabel("GPU acceleration (NVIDIA CUDA)")
        title.setObjectName("ModelName")
        if gpu.ACTIVE:
            text = "Active. Local models run on your NVIDIA GPU. Pick Whisper Large V3 Turbo · GPU for the fastest local transcription."
        elif gpu.is_installed():
            text = "Installed. Restart Cadence to run local models on your NVIDIA GPU."
        elif not gpu.has_nvidia_gpu():
            text = "No NVIDIA GPU driver found on this PC, so this does not apply."
        else:
            text = (
                f"Runs local models on your RTX GPU, much faster than CPU. "
                f"About {gpu.DOWNLOAD_MB:,} MB download, about 1.9 GB on disk."
            )
        meta = QLabel(text)
        meta.setObjectName("ModelMeta")
        meta.setWordWrap(True)
        info.addWidget(title)
        info.addWidget(meta)
        cl.addLayout(info, 1)

        job = getattr(self, "_gpu_job", None)
        if job is not None:
            bar = QProgressBar()
            bar.setObjectName("ModelProgress")
            bar.setRange(0, 100)
            bar.setValue(job.get("pct", 0))
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            bar.setFixedWidth(180)
            job["bar"] = bar
            status = QLabel(job.get("text", "Starting…"))
            status.setObjectName("ModelStatus")
            job["status"] = status
            cl.addWidget(bar)
            cl.addWidget(status)
        elif not gpu.is_installed() and gpu.has_nvidia_gpu():
            btn = QPushButton("Download GPU pack")
            btn.setObjectName("ModelDownloadBtn")
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(self._download_gpu_pack)
            cl.addWidget(btn)
        layout.addWidget(card)

    def _download_gpu_pack(self) -> None:
        if getattr(self, "_gpu_job", None) is not None:
            return
        thread = QThread(self)
        worker = GpuDownloadWorker()
        worker.moveToThread(thread)
        job: dict = {"thread": thread, "worker": worker, "pct": 0, "text": "Starting…"}
        self._gpu_job = job

        def on_progress(downloaded: int, total: int, eta: float) -> None:
            pct = int(downloaded / total * 100) if total else 0
            text = f"{downloaded / 1e6:,.0f} / {total / 1e6:,.0f} MB"
            job["pct"], job["text"] = pct, text
            try:
                if job.get("bar") is not None:
                    job["bar"].setValue(pct)
                if job.get("status") is not None:
                    job["status"].setText(text)
            except RuntimeError:
                pass  # the card was rebuilt mid-download

        def on_finished(ok: bool, msg: str) -> None:
            self._gpu_job = None
            thread.quit()
            thread.wait(3000)
            self._models_message = msg
            self._refresh_models()

        relay = _UiRelay(on_progress, on_finished, self)
        worker.progress.connect(relay.relay_progress, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(relay.relay_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        thread.start()
        self._refresh_models()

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

        # ONE right-side group in the same row: [Grade badge] [one status/action].
        # No separate far-right status label — "Active" appears exactly once (the pill).
        actions = QHBoxLayout()
        actions.setSpacing(8)

        if job is not None:
            job_box = QVBoxLayout()
            job_box.setSpacing(4)
            self._attach_download_ui(spec, job_box, job)
            actions.addLayout(job_box)
        else:
            if spec.id == active_id:
                pill_btn = QPushButton("Active")
                pill_btn.setObjectName("ModelActivePill")
                pill_btn.setProperty("status", "ready")
                pill_btn.setEnabled(False)
                actions.addWidget(pill_btn)
            elif found:
                use_btn = QPushButton("Use")
                use_btn.setObjectName("ModelActionBtn")
                use_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                use_btn.clicked.connect(lambda _, s=spec: self._select_model(s))
                actions.addWidget(use_btn)
            else:
                dl_btn = QPushButton("Download")
                dl_btn.setObjectName("ModelDownloadBtn")
                dl_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                dl_btn.clicked.connect(lambda _, s=spec: self._download_model(s))
                actions.addWidget(dl_btn)

            if found:
                del_btn = QPushButton("Delete")
                del_btn.setObjectName("ModelDeleteBtn")
                del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                del_btn.setToolTip(f"Remove {spec.name} from disk (~{spec.size_mb:,} MB).")
                del_btn.clicked.connect(lambda _, s=spec: self._delete_model(s))
                actions.addWidget(del_btn)

        cl.addLayout(actions)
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
        self.show_toast(f"Active model: {spec.name}")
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
            "telemetry": DownloadTelemetry(spec.name),
        }
        self._model_jobs[spec.id] = job

        def on_progress(downloaded: int, total: int, eta: float) -> None:
            current = self._model_jobs.get(spec.id)
            if current is None:
                return
            pct = int(downloaded / total * 100) if total else 0
            text = current["telemetry"].update(downloaded, total)
            try:
                bar = current.get("progress")
                if bar is not None:
                    bar.setValue(pct)
                label = current.get("eta")
                if label is not None:
                    label.setText(text)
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

        relay = _UiRelay(on_progress, on_finished, self)
        worker.progress.connect(relay.relay_progress, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(relay.relay_finished, Qt.ConnectionType.QueuedConnection)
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
            ("Sound Cues", 3),
            ("Plans", 4),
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

        split.addWidget(sidebar)

        self._stack = QStackedWidget()
        self._stack.setObjectName("SettingsContent")
        self._shortcut_buttons: dict[str, list[ShortcutRecorderButton]] = {}
        self._pages = [
            self._build_profile_page(),
            self._build_engine_page(),
            self._build_mic_page(),
            self._build_sound_page(),
            self._build_plans_page(),
        ]
        for idx, p in enumerate(self._pages):
            if idx == 1:
                self._stack.addWidget(p)  # Engine page already owns its QScrollArea
            else:
                scroll = _configure_scroll_area(QScrollArea())
                scroll.setObjectName(f"SettingsScroll{idx}")
                scroll.setWidget(p)
                self._stack.addWidget(scroll)
        split.addWidget(self._stack, 1)

        v.addLayout(split)
        self._switch_settings_tab(0)
        self._sync_startup_state()

    def show_toast(self, message: str) -> None:
        """Forward to the main window's toast (the dialog has none of its own)."""
        parent = self.parent()
        if parent is not None and hasattr(parent, "show_toast"):
            parent.show_toast(message)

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

    def _sync_design_buttons(self) -> None:
        current = self.db.get_setting("ui_design", "refined")
        for value, btn in getattr(self, "_design_buttons", {}).items():
            btn.setProperty("active", "true" if value == current else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_design_clicked(self, design: str) -> None:
        """Switch between the Refined and the Classic look right away; the choice is remembered."""
        self.db.set_setting("ui_design", "classic" if design == "classic" else "refined")
        self._sync_design_buttons()
        self.theme_changed.emit(THEME.mode)  # re-applies the stylesheet with the new design
        self.show_toast("Design: Classic" if design == "classic" else "Design: Refined")

    def _on_theme_clicked(self, mode: ThemeMode) -> None:
        self.theme_changed.emit(mode)
        self.show_toast("Theme: Warm Espresso" if mode == ThemeMode.WARM_ESPRESSO else "Theme: Warm Cream")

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

        design_lbl = QLabel("Design")
        design_lbl.setObjectName("SectionLabel")
        cl.addWidget(design_lbl)
        design_row = QHBoxLayout()
        design_row.setSpacing(10)
        self._design_buttons: dict[str, QPushButton] = {}
        for label, value in (("Refined", "refined"), ("Classic", "classic")):
            btn = QPushButton(label)
            btn.setObjectName("ThemeBtn")
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(lambda _=False, v=value: self._on_design_clicked(v))
            design_row.addWidget(btn)
            self._design_buttons[value] = btn
        design_row.addStretch()
        cl.addLayout(design_row)
        self._sync_design_buttons()

        pill_lbl = QLabel("Floating pill")
        pill_lbl.setObjectName("SectionLabel")
        cl.addWidget(pill_lbl)
        pill_row = QHBoxLayout()
        pill_row.setSpacing(10)
        self._pill_mode_buttons: dict[str, QPushButton] = {}
        for label, value in (("Wave Only", "dynamic"), ("Wave + Live Preview", "live_preview")):
            btn = QPushButton(label)
            btn.setObjectName("ThemeBtn")  # same segmented look as the Theme toggle above
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(lambda _=False, m=value: self._on_pill_mode_clicked(m))
            pill_row.addWidget(btn)
            self._pill_mode_buttons[value] = btn
        reset_pill = QPushButton("Reset pill position")
        reset_pill.setObjectName("SecondaryButton")
        reset_pill.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        reset_pill.clicked.connect(self._reset_pill_position)
        pill_row.addWidget(reset_pill)
        pill_row.addStretch()
        cl.addLayout(pill_row)
        self._sync_pill_mode_buttons(s.get("pill_mode", "dynamic"))

        pos_row = QHBoxLayout()
        pos_row.setSpacing(10)
        self._pill_position_buttons: dict[str, QPushButton] = {}
        for label in ("Bottom", "Top", "Left", "Right"):
            btn = QPushButton(label)
            btn.setObjectName("ThemeBtn")
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(lambda _=False, e=label.lower(): self._on_pill_position_clicked(e))
            pos_row.addWidget(btn)
            self._pill_position_buttons[label.lower()] = btn
        pos_row.addStretch()
        cl.addLayout(pos_row)
        self._sync_pill_position_buttons()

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

    def _current_pill_edge(self) -> str:
        raw = self.db.get_setting("pill_position", "").strip().lower()
        if raw in ("bottom", "top", "left", "right"):
            return raw
        controller = self._controller
        if controller is not None and hasattr(controller, "load_pill_edge"):
            try:
                return str(controller.load_pill_edge()).lower()
            except Exception:  # noqa: BLE001
                pass
        return "bottom"

    def _sync_pill_position_buttons(self) -> None:
        edge = self._current_pill_edge()
        for value, btn in getattr(self, "_pill_position_buttons", {}).items():
            btn.setProperty("active", "true" if value == edge else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_pill_position_clicked(self, edge: str) -> None:
        edge = str(edge).lower()
        if self._controller is not None and hasattr(self._controller, "move_pill_to_edge"):
            self._controller.move_pill_to_edge(edge)
        elif edge == "bottom" and self._controller is not None and hasattr(self._controller, "reset_pill_position"):
            self._controller.reset_pill_position()
        # pill_position is the persisted dock state ("bottom" is the default/reset)
        self.db.set_setting("pill_position", edge)
        self._sync_pill_position_buttons()
        self.show_toast(f"Pill moved to {edge.capitalize()}")

    def _reset_pill_position(self) -> None:
        """Reset = Bottom-Center (the Bottom selector button does the same)."""
        self._on_pill_position_clicked("bottom")

    def _sync_pill_mode_buttons(self, mode: str) -> None:
        mode = "live_preview" if mode == "live_preview" else "dynamic"
        for value, btn in self._pill_mode_buttons.items():
            btn.setProperty("active", "true" if value == mode else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def current_pill_mode(self) -> str:
        return next((v for v, b in self._pill_mode_buttons.items() if b.property("active") == "true"), "dynamic")

    def _on_pill_mode_clicked(self, mode: str) -> None:
        if self._controller is not None and hasattr(self._controller, "update_pill_mode"):
            self._controller.update_pill_mode(mode)  # persists + updates the live pill
        else:
            self.db.set_setting("pill_mode", mode)
        self._sync_pill_mode_buttons(mode)
        self.show_toast("Pill: Wave + Live Preview" if mode == "live_preview" else "Pill: Wave Only")

    def _on_name_changed(self, name: str) -> None:
        """Persist the user's name as they type and keep the greeting live."""
        self.db.set_setting("user_name", name.strip())  # saved on every keystroke; no toast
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
        self.show_toast("Starts with Windows" if actual else "Won't start with Windows")

    def _build_engine_page(self) -> QWidget:
        page = QWidget()
        scroll = _configure_scroll_area(QScrollArea())
        scroll.setObjectName("EngineScroll")
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        s = self.db.get_all_settings()

        asr_card = self._card("SPEECH RECOGNITION")
        al = QVBoxLayout(asr_card)
        al.setContentsMargins(16, 16, 16, 16)
        al.setSpacing(10)

        self._active_engine_lbl = QLabel()
        self._active_engine_lbl.setObjectName("ActiveEngineLabel")
        self._active_engine_lbl.setWordWrap(True)
        al.addWidget(self._active_engine_lbl)

        al.addWidget(QLabel("Transcription engine"))
        self._asr_provider = StyledComboBox()
        for text, value in (
            ("Auto — Groq Whisper first, your local model as fallback", "auto"),
            ("Local model only (offline)", "parakeet_onnx"),
            ("Self-hosted HTTP server (advanced)", "parakeet_http"),
        ):
            self._asr_provider.addItem(text, value)
        current = s.get("asr_provider", "auto")
        current = "auto" if current in ("", "cloud_openai") else current
        self._asr_provider.setCurrentIndex(max(self._asr_provider.findData(current), 0))
        al.addWidget(self._asr_provider)

        al.addWidget(QLabel("Cloud Whisper model (Groq, uses your Groq key; falls back to your local model)"))
        self._asr_cloud_model = StyledComboBox()
        self._asr_cloud_model.addItem("whisper-large-v3  (recommended: slow speech, Hinglish)", "whisper-large-v3")
        self._asr_cloud_model.addItem("whisper-large-v3-turbo  (lowest latency)", "whisper-large-v3-turbo")
        idx = self._asr_cloud_model.findData(s.get("asr_cloud_model", "whisper-large-v3"))
        self._asr_cloud_model.setCurrentIndex(max(idx, 0))
        al.addWidget(self._asr_cloud_model)
        al.addWidget(QLabel("Language mode"))
        self._asr_language = StyledComboBox()
        self._asr_language.addItem("English + Hinglish (Auto)", "auto")
        self._asr_language.addItem("English only", "en")
        self._asr_language.addItem("Hinglish priority", "hi")
        lang = s.get("asr_language", "auto") or "auto"
        self._asr_language.setCurrentIndex(max(self._asr_language.findData(lang), 0))
        al.addWidget(self._asr_language)
        hint = QLabel("Auto uses Groq Whisper (Hinglish + English) whenever a Groq key is saved. Local models run fully offline (Parakeet is English-only; Whisper handles Hinglish).")
        hint.setObjectName("DialogSubtitle")
        hint.setWordWrap(True)
        al.addWidget(hint)

        al.addWidget(QLabel("Local model folder"))
        self._parakeet_dir = QLineEdit(s.get("parakeet_model_dir", ""))
        self._parakeet_dir.setPlaceholderText("Set automatically when you pick a model in Models")
        al.addWidget(self._parakeet_dir)

        al.addWidget(QLabel("HTTP server URL (advanced)"))
        self._parakeet_http = QLineEdit(s.get("parakeet_http_url", "http://127.0.0.1:8000/v1/audio/transcriptions"))
        al.addWidget(self._parakeet_http)

        layout.addWidget(asr_card)

        llm_card = self._card("FAST LLM CLEANUP + AUTO-DICTIONARY")
        ll = QVBoxLayout(llm_card)
        ll.setContentsMargins(16, 16, 16, 16)
        ll.setSpacing(10)

        ll.addWidget(QLabel("Enable LLM cleanup (optional)"))
        self._llm_enabled = SmoothToggleSwitch(s.get("enable_llm_cleanup", "false").lower() == "true")
        ll.addWidget(self._toggle_row(
            "Clean up transcripts with an LLM",
            "Opt-in. 4 s per provider, 6 s total across Groq, NVIDIA NIM, OpenRouter and Gemini; falls back instantly to Light.",
            self._llm_enabled,
        ))

        ll.addWidget(QLabel("Cleanup level"))
        self._cleanup_level = StyledComboBox()
        self._cleanup_level.addItem("None — raw transcript", "none")
        self._cleanup_level.addItem("Light — instant, deterministic (default)", "light")
        self._cleanup_level.addItem("Medium — optional LLM may reword lightly", "medium")
        _level = s.get("cleanup_level", "light") or "light"
        self._cleanup_level.setCurrentIndex(max(self._cleanup_level.findData(_level), 0))
        ll.addWidget(self._cleanup_level)

        ll.addWidget(QLabel("Base URL"))
        self._llm_base_url = QLineEdit(s.get("llm_base_url", "https://api.groq.com/openai/v1"))
        ll.addWidget(self._llm_base_url)

        ll.addWidget(QLabel("Model"))
        self._llm_model = QLineEdit(s.get("llm_model", "openai/gpt-oss-120b"))
        ll.addWidget(self._llm_model)

        ll.addWidget(QLabel("1. Groq API key (primary, fastest)"))
        self._llm_api_key = self._key_field(s, "llm_api_key")
        ll.addWidget(self._llm_api_key)

        ll.addWidget(QLabel("2. NVIDIA NIM API key (nvapi-...)"))
        self._nvidia_key = self._key_field(s, "nvidia_api_key")
        ll.addWidget(self._nvidia_key)
        ll.addWidget(QLabel("NVIDIA NIM model"))
        self._nvidia_model = QLineEdit(s.get("nvidia_model", "nvidia/nemotron-3.5-lightning-30b-a3b"))
        ll.addWidget(self._nvidia_model)
        nvidia_note = QLabel("Free personal prototyping tier (~40 RPM). Skip for confidential client/financial notes.")
        nvidia_note.setObjectName("DialogSubtitle")
        nvidia_note.setWordWrap(True)
        ll.addWidget(nvidia_note)

        ll.addWidget(QLabel("3. OpenRouter API key (fallback)"))
        self._openrouter_key = self._key_field(s, "openrouter_api_key")
        ll.addWidget(self._openrouter_key)
        ll.addWidget(QLabel("OpenRouter model (openrouter/free auto-picks a working free model)"))
        or_row = QHBoxLayout()
        self._openrouter_model = StyledComboBox()
        self._openrouter_model.setEditable(True)
        self._openrouter_model.addItem("openrouter/free")
        self._openrouter_model.setCurrentText(s.get("openrouter_model", "openrouter/free") or "openrouter/free")
        or_row.addWidget(self._openrouter_model, 1)
        refresh = QPushButton("Refresh Free Models")
        refresh.setObjectName("SecondaryButton")
        refresh.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        refresh.clicked.connect(self._refresh_free_models)
        self._refresh_models_btn = refresh
        or_row.addWidget(refresh)
        ll.addLayout(or_row)

        ll.addWidget(QLabel("4. Google Gemini API key (fallback)"))
        self._gemini_key = self._key_field(s, "gemini_api_key")
        ll.addWidget(self._gemini_key)
        ll.addWidget(QLabel("Gemini model"))
        self._gemini_model = QLineEdit(s.get("gemini_model", "gemini-2.5-flash"))
        ll.addWidget(self._gemini_model)

        ll.addWidget(QLabel("Auto-learn new terms to custom dictionary"))
        self._auto_dict = SmoothToggleSwitch(s.get("auto_learn_dictionary", "true").lower() == "true")
        ll.addWidget(self._toggle_row(
            "Learn new words",
            "Suggest new names and terms for your dictionary. You confirm each one first.",
            self._auto_dict,
        ))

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
        for field in (
            self._parakeet_dir, self._parakeet_http, self._llm_base_url, self._llm_model,
            self._llm_api_key, self._nvidia_key, self._nvidia_model, self._openrouter_key, self._gemini_key, self._gemini_model,
        ):
            field.textChanged.connect(self._on_engine_field_changed)
        self._asr_provider.currentTextChanged.connect(self._on_engine_field_changed)
        self._asr_provider.currentTextChanged.connect(lambda _t: self._refresh_active_engine())
        self._asr_cloud_model.currentTextChanged.connect(lambda _t: self._refresh_active_engine())
        self._refresh_active_engine()
        self._asr_cloud_model.currentTextChanged.connect(self._on_engine_field_changed)
        self._asr_language.currentTextChanged.connect(self._on_engine_field_changed)
        self._openrouter_model.currentTextChanged.connect(self._on_engine_field_changed)
        self._llm_enabled.toggled.connect(self._on_engine_field_changed)
        self._cleanup_level.currentTextChanged.connect(self._on_engine_field_changed)
        self._auto_dict.toggled.connect(self._on_engine_field_changed)
        self._retention_spin.valueChanged.connect(self._on_engine_field_changed)
        layout.addWidget(save_btn)
        layout.addStretch()

        scroll.setWidget(inner)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    @staticmethod
    def _toggle_row(title: str, description: str, toggle: QWidget) -> QFrame:
        """Rounded settings row: bold title, muted description, pill switch on the right."""
        row = QFrame()
        row.setObjectName("ToggleRow")
        h = QHBoxLayout(row)
        h.setContentsMargins(14, 12, 14, 12)
        h.setSpacing(16)
        text = QVBoxLayout()
        text.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("ToggleTitle")
        d = QLabel(description)
        d.setObjectName("ToggleDesc")
        d.setWordWrap(True)
        text.addWidget(t)
        text.addWidget(d)
        h.addLayout(text, 1)
        h.addWidget(toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    @staticmethod
    def _key_field(s: dict[str, str], key: str) -> QLineEdit:
        """Masked, always-empty key input: the saved key is never loaded into the UI."""
        field = QLineEdit()
        field.setEchoMode(QLineEdit.EchoMode.Password)
        saved = bool(s.get(key, "").strip())
        field.setPlaceholderText("••••  Saved — type to replace" if saved else "Paste API key (optional)")
        return field

    def _refresh_free_models(self) -> None:
        """GET openrouter.ai/api/v1/models and list the free ones."""
        from cadence.core.cleaner import fetch_openrouter_free_models

        current = self._openrouter_model.currentText()
        try:
            models = fetch_openrouter_free_models()
        except Exception:
            self.show_toast("Couldn't reach OpenRouter")
            return
        self._openrouter_model.clear()
        self._openrouter_model.addItems(models)
        self._openrouter_model.setCurrentText(current or "openrouter/free")
        self.show_toast(f"{len(models) - 1} free models found")

    def _on_engine_field_changed(self, *_args) -> None:
        """Mark the engine form dirty; values commit on the Save button."""
        if getattr(self, "_engine_save_btn", None) is not None:
            self._engine_save_btn.setEnabled(True)

    def _refresh_active_engine(self) -> None:
        """Live "Active Transcription: ..." line reflecting the form (not yet saved)."""
        preview = dict(self.db.get_all_settings())
        preview["asr_provider"] = self._asr_provider.currentData() or "auto"
        preview["asr_cloud_model"] = self._asr_cloud_model.currentData() or "whisper-large-v3"
        if self._llm_api_key_typed():
            preview["llm_api_key"] = "set"  # presence only
        label = active_engine_label(preview)
        if effective_asr_provider(preview) == "cloud":
            label += "  ·  fallback: " + local_engine_label(preview)
        elif (self._asr_provider.currentData() or "auto") == "auto":
            label += "  ·  add a Groq key below to use Groq Whisper"
        self._active_engine_lbl.setText(f"Active Transcription: {label}")

    def _llm_api_key_typed(self) -> bool:
        field = getattr(self, "_llm_api_key", None)
        return bool(field is not None and field.text().strip())

    def _save_engine_settings(self) -> None:
        s = self.db.get_all_settings()
        self.db.set_setting("asr_provider", self._asr_provider.currentData() or "auto")
        self.db.set_setting("parakeet_model_dir", self._parakeet_dir.text().strip())
        self.db.set_setting("parakeet_http_url", self._parakeet_http.text().strip())
        self.db.set_setting("cleanup_level", self._cleanup_level.currentData() or "light")
        self.db.set_setting("enable_llm_cleanup", "true" if self._llm_enabled.isChecked() else "false")
        self.db.set_setting("llm_enabled", "true" if self._llm_enabled.isChecked() else "false")  # legacy mirror
        self.db.set_setting("auto_learn_dictionary", "true" if self._auto_dict.isChecked() else "false")
        self.db.set_setting("llm_base_url", self._llm_base_url.text().strip())
        self.db.set_setting("llm_model", self._llm_model.text().strip())
        self.db.set_setting("asr_cloud_model", self._asr_cloud_model.currentData() or "whisper-large-v3")
        self.db.set_setting("asr_language", self._asr_language.currentData() or "auto")
        self.db.set_setting("openrouter_model", self._openrouter_model.currentText().strip() or "openrouter/free")
        self.db.set_setting("gemini_model", self._gemini_model.text().strip() or "gemini-2.5-flash")
        self.db.set_setting("nvidia_model", self._nvidia_model.text().strip() or "nvidia/nemotron-3.5-lightning-30b-a3b")
        # NEVER overwrite a saved key with a blank/masked value — only write when typed
        for field, key in (
            (self._llm_api_key, "llm_api_key"),
            (self._nvidia_key, "nvidia_api_key"),
            (self._openrouter_key, "openrouter_api_key"),
            (self._gemini_key, "gemini_api_key"),
        ):
            new_key = field.text().strip()
            if new_key:
                self.db.set_setting(key, new_key)
                field.clear()
                field.setPlaceholderText("••••  Saved — type to replace")
        self.db.set_setting("retention_hours", str(self._retention_spin.value()))
        self.db.purge_expired()
        parent = self.parent()
        if parent is not None and hasattr(parent, "refresh_history"):
            parent.refresh_history()
        self._refresh_active_engine()
        if parent is not None and hasattr(parent, "update_engine_status"):
            parent.update_engine_status()
        if self._controller is not None and hasattr(self._controller, "warmup_engine"):
            self._controller.warmup_engine()  # background; no-op unless local is needed
        self.show_toast("Settings applied")

    def _build_mic_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)

        card = self._card("MICROPHONE")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(10)

        cl.addWidget(QLabel("Input device"))
        self._mic_combo = StyledComboBox()
        self._mic_combo.currentTextChanged.connect(self._on_engine_field_changed)
        cl.addWidget(self._mic_combo)

        self._mic_status = QLabel("")
        self._mic_status.setObjectName("DialogSubtitle")
        self._mic_status.setWordWrap(True)
        cl.addWidget(self._mic_status)

        row = QHBoxLayout()
        row.addStretch()
        refresh = QPushButton("Refresh list")
        refresh.setObjectName("SecondaryButton")
        refresh.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        refresh.clicked.connect(lambda: self._populate_mics(refresh=True, announce=True))
        row.addWidget(refresh)
        apply_mic = QPushButton("Apply")
        apply_mic.setObjectName("PrimaryButton")
        apply_mic.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        apply_mic.clicked.connect(self._apply_mic)
        row.addWidget(apply_mic)
        cl.addLayout(row)

        layout.addWidget(card)
        layout.addStretch()
        # Plain list only: rescanning (re-initialising PortAudio) happens on the explicit
        # Refresh button, never while the Settings page is being built.
        self._populate_mics(refresh=False)
        return page

    def _populate_mics(self, refresh: bool = False, announce: bool = False) -> None:
        """Fill the mic list (refresh=True rescans so newly plugged-in mics appear)."""
        s = self.db.get_all_settings()
        self._mic_combo.blockSignals(True)
        self._mic_combo.clear()
        self._mic_combo.addItem(SYSTEM_DEFAULT_MIC_LABEL, None)
        for idx, name in AudioRecorder.list_input_devices(refresh=refresh):
            self._mic_combo.addItem(name, idx)
        saved_name = s.get("audio_device_name", "")
        saved_idx = s.get("audio_device_index", "")
        if saved_name in ("", "System default microphone") or saved_name == SYSTEM_DEFAULT_MIC_LABEL:
            pos = 0  # Auto-Follow is the default and always the top item
        else:
            pos = self._mic_combo.findText(saved_name)
            if pos < 0 and saved_idx.isdigit():
                pos = self._mic_combo.findData(int(saved_idx))
        self._mic_combo.setCurrentIndex(max(pos, 0))
        self._mic_combo.blockSignals(False)
        if (
            saved_name
            and saved_name not in ("System default microphone", SYSTEM_DEFAULT_MIC_LABEL)
            and self._mic_combo.findText(saved_name) < 0
        ):
            self._mic_status.setText(f"\u201c{saved_name}\u201d is not connected; Cadence uses the system default until it is back.")
        elif self._mic_combo.currentIndex() == 0:
            self._mic_status.setText("Follows Windows' active default microphone automatically — plug in headphones and Cadence switches with them.")
        else:
            self._mic_status.setText("Cadence records at the mic's own sample rate and converts to 16 kHz automatically.")
        if announce:
            self.show_toast(f"Found {self._mic_combo.count() - 1} microphone(s)")

    def _apply_mic(self) -> None:
        idx = self._mic_combo.currentData()
        name = self._mic_combo.currentText() if idx is not None else SYSTEM_DEFAULT_MIC_LABEL
        self.db.set_setting("audio_device_index", str(idx) if idx is not None else "")
        self.db.set_setting("audio_device_name", name)
        if self._controller is not None and hasattr(self._controller, "update_audio_device"):
            try:
                self._controller.update_audio_device(idx, name)
            except Exception as exc:  # noqa: BLE001 - keep Settings usable
                self.show_toast(f"Couldn't open microphone: {exc}")
                return
        self._mic_status.setText("Cadence records at the mic's own sample rate and converts to 16 kHz automatically.")
        self.show_toast(f"Microphone updated: {name}")

    # ---- live shortcut recording (delegates to the main window when present) --

    def _parent_window(self):
        parent = self.parent()
        return parent if parent is not None and hasattr(parent, "apply_shortcut") else None

    def _set_hotkeys_suspended(self, suspended: bool) -> None:
        parent = self._parent_window()
        if parent is not None:
            parent._set_hotkeys_suspended(suspended)
        elif self._controller is not None and hasattr(self._controller, "set_hotkeys_suspended"):
            self._controller.set_hotkeys_suspended(suspended)

    def _sync_shortcut(self, key: str, spec: str) -> None:
        for btn in self._shortcut_buttons.get(key, []):
            btn.set_shortcut(spec)

    def _sync_all_shortcuts(self) -> None:
        s = self.db.get_all_settings()
        for key, buttons in self._shortcut_buttons.items():
            for btn in buttons:
                btn.set_shortcut(s.get(key, ""))

    def _on_settings_shortcut_changed(self, key: str, spec: str) -> None:
        parent = self._parent_window()
        if parent is not None:
            parent.apply_shortcut(key, spec)  # persists + reloads hook + syncs both pages + toast
            return
        from cadence.core.hotkeys import normalize_shortcut

        normalized = normalize_shortcut(spec) or spec
        self.db.set_setting(key, normalized)
        if self._controller is not None and hasattr(self._controller, "reload_hotkeys"):
            self._controller.reload_hotkeys()
        self._sync_shortcut(key, normalized)
        self.show_toast("Shortcut updated")

    def _build_shortcuts_page(self) -> QWidget:
        from cadence.core.hotkeys import SHORTCUT_ACTIONS, validate_shortcut

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(16)
        layout.addWidget(_section_label("GLOBAL SHORTCUTS"))
        s = self.db.get_all_settings()
        for key, label in SHORTCUT_ACTIONS:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addStretch()
            btn = ShortcutRecorderButton(
                s.get(key, ""),
                allow_escape=(key == "hotkey_cancel"),
                validator=lambda new_spec, k=key: validate_shortcut(k, new_spec, self.db.get_all_settings()),
                on_capture_started=lambda: self._set_hotkeys_suspended(True),
                on_capture_stopped=lambda: self._set_hotkeys_suspended(False),
            )
            btn.shortcut_changed.connect(lambda new_spec, k=key: self._on_settings_shortcut_changed(k, new_spec))
            btn.shortcut_rejected.connect(lambda msg: self.show_toast(msg))
            self._shortcut_buttons.setdefault(key, []).append(btn)
            row.addWidget(btn)
            layout.addLayout(row)
            line = QFrame()
            line.setFixedHeight(1)
            line.setObjectName("FeedDivider")
            layout.addWidget(line)
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.setObjectName("SecondaryButton")
        reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        def _reset() -> None:
            parent = self._parent_window()
            if parent is not None:
                parent.reset_shortcuts()
            else:
                from cadence.config import DEFAULT_SETTINGS

                for k in self._shortcut_buttons:
                    self.db.set_setting(k, DEFAULT_SETTINGS[k])
                if self._controller is not None and hasattr(self._controller, "reload_hotkeys"):
                    self._controller.reload_hotkeys()
                self._sync_all_shortcuts()
                self.show_toast("Shortcuts reset to defaults")

        reset_btn.clicked.connect(_reset)
        layout.addWidget(reset_btn)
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