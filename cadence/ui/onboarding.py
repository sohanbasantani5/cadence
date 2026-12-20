"""First-Run Onboarding Wizard for Cadence.

Steps:

  1. Your name — "What should Cadence call you?" (saved to ``user_name``)
  2. Local speech model — pick Parakeet v3 (default), Canary 180M, or Whisper Small.
     Models already on disk are detected and marked Installed (Use / Re-download).
     Otherwise Download scans local PC folders first (zero re-download), then fetches
     in parallel with live % / MB / speed / ETA telemetry and a Cancel button.
  3. Free Groq API key — link to console.groq.com/keys, crisp 3-step guide,
     masked password input. Gated Continue: enabled only when a local model is
     verified on disk AND an API key is pasted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QThread, QObject, Signal
from PySide6.QtGui import QCursor, QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cadence.config import THEME
from cadence.core.database import Database
from cadence.core.downloader import DownloadTelemetry
from cadence.core.models import (
    MODEL_REGISTRY,
    ModelSpec,
    check_local_model_files,
    default_model,
    download_model_with_progress,
    is_model_downloaded,
    local_search_dirs,
    verify_model_loads,
)
from cadence.ui.icons import IconName, IconWidget, cadence_logo_pixmap


# ----------------------------------------------------------------------
# Pure gating logic (easy to unit-test)
# ----------------------------------------------------------------------


def onboarding_required(settings: dict[str, str], model_ready: bool) -> bool:
    """True when the wizard must run."""
    if settings.get("onboarding_complete", "false").lower() == "true":
        return False
    if not settings.get("user_name", "").strip():
        return True
    if not model_ready:
        return True
    if not settings.get("llm_api_key", "").strip():
        return True
    return False


def can_continue(name: str, model_ready: bool, api_key: str) -> bool:
    """True when the Continue button should be enabled."""
    return bool(name.strip()) and bool(model_ready) and bool(api_key.strip())


# ----------------------------------------------------------------------
# Download worker for onboarding (runs in a background QThread)
# ----------------------------------------------------------------------


class ModelDownloadWorker(QObject):
    progress = Signal(int, int, float)  # bytes, total, eta
    finished = Signal(bool, str)  # success, message
    status = Signal(str)

    def __init__(self, spec: ModelSpec, local_dirs: list[Path], force: bool = False) -> None:
        super().__init__()
        self._spec = spec
        self._local_dirs = local_dirs
        self._force = force
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        try:
            if not self._force:
                self.status.emit(f"Scanning your PC for {self._spec.name}...")
                found, source = check_local_model_files(self._spec, self._local_dirs)
                if found:
                    self.status.emit(f"Found locally at {source}, linking...")
                    self.finished.emit(True, f"{self._spec.name} linked from {source} (zero re-download).")
                    return

            def progress_cb(downloaded: int, total: int, eta: float) -> None:
                if not self._cancelled:
                    self.progress.emit(downloaded, total, eta)

            ok, msg = download_model_with_progress(
                self._spec,
                progress_cb,
                self.is_cancelled,
                local_dirs=self._local_dirs,
                force=self._force,
            )
            self.finished.emit(ok, "Download cancelled." if self._cancelled else msg)
        except Exception as exc:  # pragma: no cover - network edge cases
            self.finished.emit(False, f"Download failed: {exc}")


class OnboardingModelCard(QFrame):
    """One selectable model card: icon, name, size/grade/speed line and a status badge.

    A ``QFrame`` (not a ``QPushButton``) so its height comes from its layout and the
    theme's ``QFrame#OnboardingModelCard`` rules replace the native blue checked-button.
    """

    clicked = Signal(object)  # the ModelSpec
    MIN_HEIGHT = 76

    def __init__(self, spec: ModelSpec, *, selected: bool = False, installed: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._interactive = True
        self.setObjectName("OnboardingModelCard")
        self.setMinimumHeight(self.MIN_HEIGHT)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        row = QHBoxLayout(self)
        row.setContentsMargins(16, 12, 16, 12)
        row.setSpacing(14)

        self._download_icon = IconWidget(IconName.DOWNLOAD, 18, lambda: THEME.warning)
        self._installed_icon = IconWidget(IconName.CHECK_CIRCLE, 18, lambda: THEME.success)
        row.addWidget(self._download_icon, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._installed_icon, 0, Qt.AlignmentFlag.AlignVCenter)

        info = QVBoxLayout()
        info.setSpacing(3)
        info.addStretch()
        self._name = QLabel(spec.name)
        self._name.setObjectName("ModelName")
        info.addWidget(self._name)
        speed = "Fastest" if spec.speed_bars >= 8 else "Fast" if spec.speed_bars >= 5 else "Lightweight"
        self._meta = QLabel(f"{spec.size_mb:,} MB  ·  Grade {spec.grade}  ·  {speed}  ·  English")
        self._meta.setObjectName("ModelMeta")
        info.addWidget(self._meta)
        info.addStretch()
        row.addLayout(info, 1)

        self._badge = QLabel()
        self._badge.setObjectName("ModelBadge")
        row.addWidget(self._badge, 0, Qt.AlignmentFlag.AlignVCenter)

        self.set_installed(installed)
        self.set_selected(selected)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self._repolish(self)

    def set_installed(self, installed: bool) -> None:
        self._installed = installed
        self._download_icon.setVisible(not installed)
        self._installed_icon.setVisible(installed)
        self._badge.setText("Installed" if installed else f"Grade {self.spec.grade}")
        self._badge.setProperty("grade", "installed" if installed else self.spec.grade)
        self._repolish(self._badge)

    def is_installed(self) -> bool:
        return self._installed

    def set_interactive(self, interactive: bool) -> None:
        """Lock selection while a download runs (the card keeps its normal look)."""
        self._interactive = interactive

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def mousePressEvent(self, event) -> None:
        if self._interactive and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.spec)
        super().mousePressEvent(event)


# ----------------------------------------------------------------------
# Wizard dialog
# ----------------------------------------------------------------------


class OnboardingWizard(QDialog):
    def __init__(
        self,
        db: Database,
        *,
        on_complete: Callable[[], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to Cadence")
        self.setObjectName("OnboardingWizard")
        self.setModal(True)
        self.resize(720, 660)

        self._db = db
        self._on_complete = on_complete
        self._name = ""
        self._spec: ModelSpec = default_model()
        self._model_ready = False
        self._api_key = ""
        self._busy = False  # a download is running
        self._worker: ModelDownloadWorker | None = None
        self._worker_thread: QThread | None = None
        self._telemetry: DownloadTelemetry | None = None
        # Presence check only; the key itself is never copied into the UI.
        self._has_saved_key = bool(db.get_setting("llm_api_key", "").strip())

        self._stack = QVBoxLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._stack.setSpacing(0)

        self._page1 = self._build_name_page()
        self._page2 = self._build_model_page()
        self._page3 = self._build_api_page()
        for page in (self._page1, self._page2, self._page3):
            self._stack.addWidget(page)

        # Footer buttons
        footer = QHBoxLayout()
        footer.setContentsMargins(48, 16, 48, 16)
        footer.setSpacing(12)
        self._back = QPushButton("Back")
        self._back.setObjectName("OnboardingBack")
        self._back.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._back.clicked.connect(lambda: self._show_page(max(self._current_index() - 1, 0)))
        self._back.setVisible(False)  # Hidden on Step 1
        footer.addWidget(self._back)
        self._status_lbl = QLabel("")
        self._status_lbl.setObjectName("OnboardingStatus")
        footer.addWidget(self._status_lbl)
        footer.addStretch()
        self._next_btn = QPushButton("Next")
        self._next_btn.setObjectName("OnboardingNext")
        self._next_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._next_btn.clicked.connect(self._next)
        self._next_btn.setEnabled(False)
        footer.addWidget(self._next_btn)
        self._stack.addLayout(footer)

        saved_name = db.get_setting("user_name", "").strip()
        if saved_name:
            self._name_input.setText(saved_name)
        self._scan_installed(auto_select=True)
        self._show_page(0)

    # ---- page navigation -------------------------------------------------

    def _show_page(self, index: int) -> None:
        for i, page in enumerate((self._page1, self._page2, self._page3)):
            page.setVisible(i == index)
        if index == 1 and not self._busy:
            self._scan_installed()
        self._update_footer()

    def _next(self) -> None:
        if self._current_index() >= 2:  # "Finish & Start"
            self.accept()
            return
        self._show_page(self._current_index() + 1)

    def _current_index(self) -> int:
        for i, page in enumerate((self._page1, self._page2, self._page3)):
            if page.isVisible():
                return i
        return 0

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._next_btn.isEnabled() and self._current_index() < 2:
                self._next()
                return
        super().keyPressEvent(event)

    # ---- Page 1: your name ---------------------------------------------

    def _build_name_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("OnboardingPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 48, 48, 48)
        layout.setSpacing(24)

        logo = QLabel()
        logo.setObjectName("OnboardingLogo")
        logo.setFixedSize(56, 56)
        logo.setPixmap(cadence_logo_pixmap(56))
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(logo, alignment=Qt.AlignmentFlag.AlignHCenter)

        step = QLabel("STEP 1 OF 3 · YOUR NAME")
        step.setObjectName("OnboardingStepLabel")
        layout.addWidget(step)

        title = QLabel("What should Cadence call you?")
        title.setObjectName("OnboardingTitle")
        layout.addWidget(title)

        subtitle = QLabel("We'll use your name in greetings and throughout the app.")
        subtitle.setObjectName("OnboardingSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        self._name_input = QLineEdit()
        self._name_input.setObjectName("OnboardingInput")
        self._name_input.setPlaceholderText("Your name")
        self._name_input.textChanged.connect(self._on_name_changed)
        layout.addWidget(self._name_input)

        layout.addStretch()
        return page

    def _on_name_changed(self, text: str) -> None:
        self._name = text.strip()
        self._update_footer()

    # ---- Page 2: local model -------------------------------------------

    def _build_model_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("OnboardingPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 36, 48, 24)
        layout.setSpacing(12)

        step = QLabel("STEP 2 OF 3 · LOCAL SPEECH MODEL")
        step.setObjectName("OnboardingStepLabel")
        layout.addWidget(step)

        title = QLabel("Choose your local speech model")
        title.setObjectName("OnboardingTitle")
        layout.addWidget(title)

        subtitle = QLabel("Cadence transcribes locally on your PC — nothing is uploaded.")
        subtitle.setObjectName("OnboardingSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        layout.addSpacing(4)

        self._model_cards: list[OnboardingModelCard] = []
        for spec in [default_model()] + [m for m in MODEL_REGISTRY.values() if not m.default]:
            card = OnboardingModelCard(spec, selected=spec.id == self._spec.id)
            card.clicked.connect(self._select_model)
            self._model_cards.append(card)
            layout.addWidget(card)
        # Back-compat alias used by older tests/tools: (widget, spec) pairs
        self._model_buttons = [(card, card.spec) for card in self._model_cards]

        self._model_status = QLabel("")
        self._model_status.setObjectName("ModelStatus")
        self._model_status.setWordWrap(True)
        self._model_status.setMinimumHeight(20)
        layout.addWidget(self._model_status)

        self._dl_progress = QProgressBar()
        self._dl_progress.setObjectName("ModelProgress")
        self._dl_progress.setRange(0, 100)
        self._dl_progress.setTextVisible(False)
        self._dl_progress.setFixedHeight(8)
        self._dl_progress.hide()
        layout.addWidget(self._dl_progress)

        dl_row = QHBoxLayout()
        dl_row.setSpacing(10)
        dl_row.addStretch()
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setObjectName("SecondaryButton")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self._cancel_download)
        self._cancel_btn.hide()
        dl_row.addWidget(self._cancel_btn)
        self._redownload_btn = QPushButton("Re-download")
        self._redownload_btn.setObjectName("SecondaryButton")
        self._redownload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._redownload_btn.clicked.connect(lambda: self._start_download(force=True))
        self._redownload_btn.hide()
        dl_row.addWidget(self._redownload_btn)
        self._dl_btn = QPushButton("Download")
        self._dl_btn.setObjectName("PrimaryButton")
        self._dl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dl_btn.clicked.connect(self._on_primary_clicked)
        dl_row.addWidget(self._dl_btn)
        layout.addLayout(dl_row)

        layout.addStretch()
        return page

    def _scan_installed(self, auto_select: bool = False) -> None:
        """Mark every model already complete in %APPDATA%\\Cadence\\models as Installed."""
        installed = {card.spec.id: is_model_downloaded(card.spec) for card in self._model_cards}
        for card in self._model_cards:
            card.set_installed(installed[card.spec.id])
        if auto_select and not installed.get(self._spec.id):
            first = next((c.spec for c in self._model_cards if installed[c.spec.id]), None)
            if first is not None:
                self._spec = first
        self._apply_selection()

    def _apply_selection(self) -> None:
        """Sync cards, status line, action buttons and Next with the selected model."""
        card = next(c for c in self._model_cards if c.spec.id == self._spec.id)
        installed = card.is_installed()
        for c in self._model_cards:
            c.set_selected(c.spec.id == self._spec.id)
        self._model_ready = installed
        if not self._busy:
            self._dl_btn.setText("Use" if installed else "Download")
            self._redownload_btn.setVisible(installed)
            self._refresh_model_status()
        self._update_footer()

    def _select_model(self, spec: ModelSpec) -> None:
        if self._busy:
            return
        self._spec = spec
        self._apply_selection()

    def _on_primary_clicked(self) -> None:
        if self._model_ready:  # "Use": the installed model is the choice
            self._next()
        else:
            self._start_download()

    # ---- Page 3: Groq API key ------------------------------------------

    def _build_api_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("OnboardingPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 48, 48, 48)
        layout.setSpacing(18)

        step = QLabel("STEP 3 OF 3 · FREE GROQ API KEY")
        step.setObjectName("OnboardingStepLabel")
        layout.addWidget(step)

        title = QLabel("Get your free Groq API key")
        title.setObjectName("OnboardingTitle")
        layout.addWidget(title)

        guide = (
            "1. Create your free Groq account.\n"
            "2. Click \"Create API Key\" and copy it.\n"
            "3. Paste it into the box below."
        )
        guide_lbl = QLabel(guide)
        guide_lbl.setObjectName("OnboardingSubtitle")
        guide_lbl.setWordWrap(True)
        layout.addWidget(guide_lbl)

        link = QLabel('<a href="https://console.groq.com/keys">Create API key on Groq console</a>')
        link.setObjectName("OnboardingLink")
        link.setOpenExternalLinks(True)
        link.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(link)

        self._key_input = QLineEdit()
        self._key_input.setObjectName("OnboardingInput")
        self._key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_input.setPlaceholderText(
            "Key already saved — leave blank to keep it" if self._has_saved_key else "gsk_..."
        )
        self._key_input.textChanged.connect(self._on_key_changed)
        layout.addWidget(self._key_input)

        self._api_status = QLabel("")
        self._api_status.setObjectName("ModelStatus")
        layout.addWidget(self._api_status)

        layout.addStretch()
        return page

    def _on_key_changed(self, text: str) -> None:
        self._api_key = text.strip()
        self._update_footer()

    # ---- footer + actions ----------------------------------------------

    def _set_status(self, text: str, status: str = "") -> None:
        self._model_status.setText(text)
        self._model_status.setProperty("status", status)
        self._model_status.style().unpolish(self._model_status)
        self._model_status.style().polish(self._model_status)

    def _refresh_model_status(self) -> None:
        if self._model_ready:
            self._set_status(f"✓ {self._spec.name} installed — ready to use", "ready")
        else:
            self._set_status("")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for card in self._model_cards:
            card.set_interactive(not busy)
        self._cancel_btn.setVisible(busy)
        self._cancel_btn.setEnabled(busy)
        self._cancel_btn.setText("Cancel")
        self._dl_progress.setVisible(busy)
        if busy:
            self._dl_progress.setValue(0)
            self._dl_btn.hide()
            self._redownload_btn.hide()
        else:
            self._dl_btn.show()
        self._update_footer()

    def _download_selected(self) -> None:  # kept for existing callers
        self._start_download()

    def _start_download(self, force: bool = False) -> None:
        if self._busy:
            return
        self._telemetry = DownloadTelemetry(self._spec.name)
        self._set_busy(True)
        self._set_status(f"Starting {self._spec.name}…")
        thread = QThread(self)
        worker = ModelDownloadWorker(self._spec, local_search_dirs(), force=force)
        worker.moveToThread(thread)
        worker.status.connect(self._model_status.setText)
        worker.progress.connect(self._on_download_progress)
        worker.finished.connect(self._on_download_finished)
        worker.finished.connect(thread.quit)
        thread.started.connect(worker.run)
        self._worker, self._worker_thread = worker, thread
        thread.start()

    def _cancel_download(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setText("Cancelling…")
        self._set_status("Cancelling and cleaning up partial files…")

    def _abort_download(self) -> None:
        """Stop a running download (window closed) and wait for the worker to exit."""
        if self._worker is not None and self._busy:
            self._worker.cancel()
        thread = self._worker_thread
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait(8000)

    def reject(self) -> None:
        self._abort_download()
        super().reject()

    def _on_download_progress(self, downloaded: int, total: int, eta: float) -> None:
        del eta  # the telemetry meter derives a smoother ETA from the rolling speed
        if not self._busy or self._telemetry is None:
            return
        self._set_status(self._telemetry.update(downloaded, total))
        self._dl_progress.setValue(int(downloaded * 100 / total) if total else 0)

    def _on_download_finished(self, ok: bool, msg: str) -> None:
        self._set_busy(False)
        self._worker = None
        self._scan_installed()  # truth comes from the files on disk
        if ok and self._model_ready:
            # Verify the model loads cleanly before trusting it.
            ok2, msg2 = verify_model_loads(self._spec)
            if ok2:
                self._set_status(f"✓ {self._spec.name} verified", "ready")
            else:
                self._model_ready = False
                self._set_status(f"⚠ {msg2}", "error")
        elif ok:
            self._set_status("⚠ Download finished but the model files are incomplete.", "error")
        else:
            cancelled = "cancel" in msg.lower()
            self._set_status(msg, "" if cancelled else "error")
        self._update_footer()

    def _update_footer(self) -> None:
        idx = self._current_index()
        enabled = False
        btn_text = "Next"
        
        if idx == 0:
            # Step 1: Next enabled when name non-empty
            enabled = bool(self._name.strip())
            btn_text = "Next"
            self._back.setVisible(False)
        elif idx == 1:
            # Step 2: Next enabled when model ready
            enabled = self._model_ready and not self._busy
            btn_text = "Next"
            self._back.setVisible(True)
        elif idx == 2:
            # Step 3: Finish & Start enabled when API key entered
            enabled = bool(self._api_key.strip()) or self._has_saved_key
            btn_text = "Finish & Start"
            self._back.setVisible(True)
        
        self._next_btn.setEnabled(enabled)
        self._next_btn.setText(btn_text)
        self._next_btn.setProperty("armed", "true" if enabled else "false")
        self._next_btn.style().unpolish(self._next_btn)
        self._next_btn.style().polish(self._next_btn)
        self._back.setEnabled(idx > 0)

    # ---- finish --------------------------------------------------------

    def accept(self) -> None:
        # Write only what the wizard owns. Never loop over DEFAULT_SETTINGS here: that
        # would overwrite saved settings (including API keys) with blank defaults.
        self._db.set_setting("user_name", self._name)
        self._db.set_setting("onboarding_complete", "true")
        self._db.set_setting("welcome_banner_dismissed", "false")
        # Persist chosen model as active
        from cadence.core.models import activate_model

        activate_model(self._db, self._spec)
        # Only store the API key if the user typed a new one
        if self._api_key:
            self._db.set_setting("llm_api_key", self._api_key)
        super().accept()
        if self._on_complete:
            self._on_complete()


def verify_model_loads(spec: ModelSpec) -> tuple[bool, str]:
    from cadence.core.models import verify_model_loads as _vl

    return _vl(spec)


def model_size_text(spec: ModelSpec) -> str:
    from cadence.core.models import model_size_text as _mst

    return _mst(spec)