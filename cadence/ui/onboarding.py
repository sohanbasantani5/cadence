"""First-Run Onboarding Wizard for Cadence.

Steps:

  1. Your name — "What should Cadence call you?" (saved to ``user_name``)
  2. Local speech model — pick Parakeet v3 (default), Canary 180M, or Whisper Small.
     Clicking Download scans local PC folders first (zero re-download), then downloads
     in-app with a live ``%`` progress bar + ETA, then verifies it loads.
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
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cadence.config import DEFAULT_SETTINGS, THEME
from cadence.core.database import Database
from cadence.core.models import (
    MODEL_REGISTRY,
    ModelSpec,
    check_local_model_files,
    default_model,
    download_model_with_progress,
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

    def __init__(self, spec: ModelSpec, local_dirs: list[Path]) -> None:
        super().__init__()
        self._spec = spec
        self._local_dirs = local_dirs
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            self.status.emit(f"Scanning your PC for {self._spec.name}...")
            found, source = check_local_model_files(self._spec, self._local_dirs)
            if found:
                self.status.emit(f"Found locally at {source}, linking...")
                self.finished.emit(True, f"{self._spec.name} linked from {source} (zero re-download).")
                return

            self.status.emit(f"Downloading {self._spec.name} ({self._spec.size_mb} MB)...")

            def progress_cb(downloaded: int, total: int, eta: float) -> None:
                if not self._cancelled:
                    self.progress.emit(downloaded, total, eta)

            ok, msg = download_model_with_progress(
                self._spec,
                progress_cb,
                lambda: self._cancelled,
            )
            self.finished.emit(ok, msg)
        except Exception as exc:  # pragma: no cover - network edge cases
            self.finished.emit(False, f"Download failed: {exc}")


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
        self.resize(700, 520)

        self._db = db
        self._on_complete = on_complete
        self._name = ""
        self._spec: ModelSpec = default_model()
        self._model_ready = False
        self._api_key = ""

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

        self._show_page(0)

    # ---- page navigation -------------------------------------------------

    def _show_page(self, index: int) -> None:
        for i, page in enumerate((self._page1, self._page2, self._page3)):
            page.setVisible(i == index)
        self._update_footer()

    def _next(self) -> None:
        self._show_page(min(self._current_index() + 1, 2))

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
        layout.setContentsMargins(48, 48, 48, 48)
        layout.setSpacing(16)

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

        # Model cards
        self._model_buttons: list[tuple[QPushButton, ModelSpec]] = []
        for spec in [default_model()] + [m for m in MODEL_REGISTRY.values() if not m.default]:
            btn = QPushButton()
            btn.setObjectName("ModelCard")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("selected", "true" if spec.id == self._spec.id else "false")
            row = QHBoxLayout(btn)
            row.setContentsMargins(16, 14, 16, 14)
            row.setSpacing(12)
            icon = IconWidget(IconName.DOWNLOAD, 16, lambda: THEME.warning)
            row.addWidget(icon)
            info = QVBoxLayout()
            name_lbl = QLabel(spec.name)
            name_lbl.setObjectName("ModelName")
            meta = QLabel(f"{model_size_text(spec)}  ·  Grade {spec.grade}")
            meta.setObjectName("ModelMeta")
            info.addWidget(name_lbl)
            info.addWidget(meta)
            row.addLayout(info, 1)
            badge = QLabel(f"Grade {spec.grade}")
            badge.setObjectName("ModelBadge")
            badge.setProperty("grade", spec.grade)
            row.addWidget(badge)
            btn.clicked.connect(lambda _, s=spec: self._select_model(s))
            self._model_buttons.append((btn, spec))
            layout.addWidget(btn)

        self._model_status = QLabel("")
        self._model_status.setObjectName("ModelStatus")
        layout.addWidget(self._model_status)

        dl_row = QHBoxLayout()
        dl_row.addStretch()
        self._dl_btn = QPushButton("Download")
        self._dl_btn.setObjectName("PrimaryButton")
        self._dl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dl_btn.clicked.connect(self._download_selected)
        dl_row.addWidget(self._dl_btn)
        layout.addLayout(dl_row)

        layout.addStretch()
        return page

    def _select_model(self, spec: ModelSpec) -> None:
        self._spec = spec
        self._model_ready = False
        self._model_status.setText("")
        for btn, s in self._model_buttons:
            btn.setProperty("selected", "true" if s.id == spec.id else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._update_footer()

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
        self._key_input.setPlaceholderText("gsk_...")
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

    def _refresh_model_status(self) -> None:
        if self._model_ready:
            self._model_status.setText(f"✓ {self._spec.name} ready on disk")
            self._model_status.setProperty("status", "ready")
        else:
            self._model_status.setText("")
            self._model_status.setProperty("status", "")
        self._model_status.style().unpolish(self._model_status)
        self._model_status.style().polish(self._model_status)

    def _download_selected(self) -> None:
        self._dl_btn.setEnabled(False)
        self._worker_thread = QThread(self)
        self._worker = ModelDownloadWorker(self._spec, local_search_dirs())
        self._worker.moveToThread(self._worker_thread)
        self._worker.status.connect(self._model_status.setText)
        self._worker.progress.connect(self._on_download_progress)
        self._worker.finished.connect(self._on_download_finished)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker_thread.started.connect(self._worker.run)
        self._worker_thread.start()

    def _on_download_progress(self, downloaded: int, total: int, eta: float) -> None:
        pct = int(downloaded / total * 100) if total else 0
        self._model_status.setText(f"Downloading {self._spec.name}: {pct}% · ETA ~{int(eta)}s")
        self._model_status.setProperty("status", "")

    def _on_download_finished(self, ok: bool, msg: str) -> None:
        self._model_status.setText(msg)
        self._model_status.setProperty("status", "ready" if ok else "error")
        self._model_status.style().unpolish(self._model_status)
        self._model_status.style().polish(self._model_status)
        if ok:
            self._model_ready = True
            # Verify load cleanly
            ok2, msg2 = verify_model_loads(self._spec)
            if ok2:
                self._model_status.setText(f"✓ {self._spec.name} verified")
            else:
                self._model_ready = False
                self._model_status.setText(f"⚠ {msg2}")
                self._model_status.setProperty("status", "error")
                self._model_status.style().unpolish(self._model_status)
                self._model_status.style().polish(self._model_status)
        self._dl_btn.setEnabled(True)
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
            enabled = self._model_ready
            btn_text = "Next"
            self._back.setVisible(True)
        elif idx == 2:
            # Step 3: Finish & Start enabled when API key entered
            enabled = bool(self._api_key.strip())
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
        settings = dict(DEFAULT_SETTINGS)
        settings["user_name"] = self._name
        settings["onboarding_complete"] = "true"
        settings["welcome_banner_dismissed"] = "false"
        for key, value in settings.items():
            self._db.set_setting(key, value)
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