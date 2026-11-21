"""Reusable minimalist UI widgets for Cadence v2."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from PySide6.QtCore import (
    Qt,
    Signal,
    QPropertyAnimation,
    QEasingCurve,
    QRect,
    QRectF,
    QTimer,
    QEvent,
    Property as pyqtProperty,
)
from PySide6.QtGui import (
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
    QColor,
    QFont,
    QCursor,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QDialog,
    QLineEdit,
    QScrollArea,
    QMessageBox,
    QApplication,
)

from cadence.config import THEME


_SRT_TIMING_RE = re.compile(r"\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}")
_SRT_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]+")


def parse_srt_terms(path: str | Path, extract_words: bool = True) -> list[str]:
    """Strip SRT numbering/timecodes and return words or whole subtitle lines."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="ignore")
    terms: list[str] = []
    for raw in text.splitlines():
        line = _SRT_TAG_RE.sub("", raw).strip()
        if not line or line.isdigit() or _SRT_TIMING_RE.search(line):
            continue
        if extract_words:
            terms.extend(_WORD_RE.findall(line))
        else:
            terms.append(line)
    return terms
from cadence.core.database import TranscriptionEntry, DictionaryWord
from cadence.ui.icons import (
    IconName,
    nav_icon,
    action_icon,
    pill_icon,
    IconWidget,
    theme_icon_ink,
)


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------


def format_timestamp(ts: float) -> str:
    dt = datetime.fromtimestamp(ts)
    now = datetime.now()
    time_str = dt.strftime("%I:%M %p").lstrip("0")
    if dt.date() == now.date():
        return time_str
    if dt.date() == (now.date() - timedelta(days=1)):
        return f"Yesterday · {time_str}"
    return dt.strftime("%b %d · ") + time_str


def format_duration(ms: int) -> str:
    sec = max(1, round(ms / 1000.0))
    if sec < 60:
        return f"{sec}s"
    return f"{sec // 60}m {sec % 60:02d}s"


def format_wpm(word_count: int, duration_ms: int) -> float:
    if duration_ms <= 0:
        return 0.0
    return word_count / (duration_ms / 60000.0)


def format_number_compact(n: int) -> str:
    if n >= 1000000:
        return f"{n / 1000000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}K"
    return str(n)


# ----------------------------------------------------------------------
# SmoothToggleSwitch — animated pill toggle
# ----------------------------------------------------------------------


class SmoothToggleSwitch(QWidget):
    """Custom animated toggle switch with pill track and sliding thumb."""

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._checked = checked
        self._thumb_pos = 1.0 if checked else 0.0  # 0.0 left/OFF, 1.0 right/ON
        self._thumb_pos_target = self._thumb_pos
        self.setFixedSize(48, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        # Animation
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._on_anim_finished)

    def isChecked(self) -> bool:
        return self._checked

    def nextCheckState(self) -> bool:
        """The state a click would select — kept explicit for API clarity."""
        return not self._checked

    def setChecked(self, checked: bool, *, animate: bool = False) -> None:
        """Set state and keep the thumb consistent with ``isChecked()``.

        Programmatic calls snap immediately to the correct side — they must
        never leave a checked toggle with its thumb stuck on the left. User
        clicks opt into the 160ms animation via ``animate=True``.
        """
        self._checked = checked
        target = 1.0 if checked else 0.0
        self._anim.stop()
        self._thumb_pos_target = target
        if animate:
            self._anim.setStartValue(self._thumb_pos)
            self._anim.setEndValue(target)
            self._anim.start()
        else:
            self._thumb_pos = target
            self.update()

    def _on_anim_finished(self) -> None:
        self._thumb_pos = self._thumb_pos_target
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(self.nextCheckState(), animate=True)
            self.toggled.emit(self._checked)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0, 0, self.width(), self.height())
        track_radius = rect.height() / 2
        thumb_radius = track_radius - 3
        thumb_diameter = thumb_radius * 2

        # Track
        if self._checked:
            track_color = QColor(THEME.accent)
        else:
            track_color = QColor(THEME.border_strong)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(rect, track_radius, track_radius)

        # Thumb position
        thumb_x = 3 + self._thumb_pos * (self.width() - thumb_diameter - 6)
        thumb_y = 3
        thumb_rect = QRectF(thumb_x, thumb_y, thumb_diameter, thumb_diameter)

        # Thumb shadow
        p.setBrush(QColor(0, 0, 0, 30))
        p.drawEllipse(thumb_rect.translated(0, 1))

        # Thumb
        p.setBrush(QColor(THEME.accent_text if self._checked else THEME.text_primary))
        p.drawEllipse(thumb_rect)

    def refresh_theme(self) -> None:
        """Repaint so track/thumb follow the newly active theme colors."""
        self.update()

    # Property for animation
    @pyqtProperty(float)
    def thumb_pos(self) -> float:
        return self._thumb_pos

    @thumb_pos.setter
    def thumb_pos(self, value: float) -> None:
        self._thumb_pos = value
        self.update()


# ----------------------------------------------------------------------
# Home Feed Card with hover-reveal actions
# ----------------------------------------------------------------------


class HomeFeedCard(QFrame):
    """Editorial flat row for Home feed with hover-reveal action bar."""

    def __init__(
        self,
        entry: TranscriptionEntry,
        *,
        on_copy: Callable[[str], None],
        on_retry: Callable[[int], None],
        on_delete: Callable[[int], None],
        on_play: Callable[[str], bool],
        on_toast: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self.entry = entry
        self.setObjectName("FeedRow")
        self.setMouseTracking(True)
        self._hover = False
        self._action_bar_visible = False
        self._on_toast = on_toast
        self._playing = False
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(200)
        self._play_timer.timeout.connect(self._check_playback)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Main content row
        content = QHBoxLayout()
        content.setSpacing(12)
        content.setContentsMargins(16, 12, 16, 12)

        # Left: timestamp + app tag (fixed ~90px)
        left_col = QVBoxLayout()
        left_col.setSpacing(2)
        meta = QLabel(f"{format_timestamp(entry.created_at)}")
        meta.setObjectName("FeedMeta")
        left_col.addWidget(meta)

        if entry.target_app:
            app_tag = QLabel(entry.target_app.replace(".exe", ""))
            app_tag.setObjectName("FeedAppTag")
            left_col.addWidget(app_tag)
        left_widget = QWidget()
        left_widget.setLayout(left_col)
        left_widget.setFixedWidth(90)
        content.addWidget(left_widget)

        # Center: transcript text (flexible)
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(2)

        if entry.display_text:
            body = QLabel(entry.display_text)
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            body.setObjectName("FeedBody")
            center_layout.addWidget(body)
        else:
            fallback = entry.error_message or "Audio saved locally. Click ⋯ → Retry Transcription to recover."
            body = QLabel(fallback)
            body.setWordWrap(True)
            body.setObjectName("FeedBodyRaw")
            center_layout.addWidget(body)

        if entry.error_message and entry.display_text:
            note = QLabel(entry.error_message)
            note.setWordWrap(True)
            note.setObjectName("FeedNote")
            center_layout.addWidget(note)

        content.addWidget(center_widget, 1)

        # Right: hover-reveal action bar
        self._action_bar = QWidget()
        self._action_bar.setFixedHeight(28)
        self._action_bar.setVisible(False)
        action_layout = QHBoxLayout(self._action_bar)
        action_layout.setContentsMargins(8, 0, 0, 0)
        action_layout.setSpacing(6)
        action_layout.addStretch()

        # Play button
        self._play_btn = QPushButton()
        self._play_btn.setFixedSize(28, 28)
        self._play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._play_btn.setObjectName("FeedActionBtn")
        self._play_icon = IconWidget(IconName.PLAY, 15, theme_icon_ink)
        self._play_icon.setParent(self._play_btn)
        self._play_icon.move(6, 6)
        self._play_btn.clicked.connect(lambda: self._toggle_play(on_play))
        self._play_btn.setToolTip("Play saved audio")
        action_layout.addWidget(self._play_btn)

        # Copy button
        self._copy_btn = QPushButton()
        self._copy_btn.setFixedSize(28, 28)
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.setObjectName("FeedActionBtn")
        self._copy_icon = IconWidget(IconName.COPY, 15, theme_icon_ink)
        self._copy_icon.setParent(self._copy_btn)
        self._copy_icon.move(6, 6)
        self._copy_btn.clicked.connect(lambda: self._handle_copy(on_copy))
        action_layout.addWidget(self._copy_btn)

        # More menu (three dots)
        self._more_btn = QPushButton()
        self._more_btn.setFixedSize(28, 28)
        self._more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._more_btn.setObjectName("FeedActionBtn")
        self._more_icon = IconWidget(IconName.MORE, 15, theme_icon_ink)
        self._more_icon.setParent(self._more_btn)
        self._more_icon.move(8, 4)
        self._more_btn.clicked.connect(lambda: self._open_menu(on_copy, on_retry, on_delete))
        action_layout.addWidget(self._more_btn)

        content.addWidget(self._action_bar)
        layout.addLayout(content)

    def enterEvent(self, event) -> None:
        self._hover = True
        self._action_bar.setVisible(True)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self._action_bar.setVisible(False)
        self.update()
        super().leaveEvent(event)

    def _handle_copy(self, on_copy: Callable[[str], None]) -> None:
        if self.entry.display_text:
            on_copy(self.entry.display_text)
            self.update()

    def _set_playing_icon(self, playing: bool) -> None:
        """Swap ▶ for ■ (and back) without leaking the old icon widget."""
        self._playing = playing
        old = self._play_icon
        if old is not None:
            old.setParent(None)
            old.deleteLater()
        name = IconName.STOP if playing else IconName.PLAY
        self._play_icon = IconWidget(name, 15, theme_icon_ink)
        self._play_icon.setParent(self._play_btn)
        self._play_icon.move(6, 6)
        self._play_btn.setToolTip("Stop playback" if playing else "Play saved audio")
        self._play_btn.update()

    def _check_playback(self) -> None:
        from cadence.core.sounds import is_playing

        if not is_playing(self.entry.audio_path):
            self._play_timer.stop()
            self._set_playing_icon(False)

    def _toggle_play(self, on_play: Callable[[str], bool]) -> None:
        from cadence.core.sounds import is_playing, stop_wav_file

        if is_playing(self.entry.audio_path):
            stop_wav_file()
            self._play_timer.stop()
            self._set_playing_icon(False)
            return

        ok = on_play(self.entry.audio_path)
        if ok:
            self._set_playing_icon(True)
            self._play_timer.start()
        elif self._on_toast:
            self._on_toast("Audio file no longer available")

    def _build_menu(
        self,
        on_copy: Callable[[str], None],
        on_retry: Callable[[int], None],
        on_delete: Callable[[int], None],
    ) -> QMenu:
        """Build the ⋯ menu — separated so its actions can be audited safely."""
        menu = QMenu(self)
        if self.entry.audio_path:
            act_retry = menu.addAction("Retry Transcription")
            act_retry.triggered.connect(lambda: on_retry(self.entry.id))
        if self.entry.clean_text:
            act_clean = menu.addAction("Copy Cleaned")
            act_clean.triggered.connect(lambda: on_copy(self.entry.clean_text))
        if self.entry.raw_text:
            act_raw = menu.addAction("Copy Raw")
            act_raw.triggered.connect(lambda: on_copy(self.entry.raw_text))
        menu.addSeparator()
        act_del = menu.addAction("Delete")
        act_del.triggered.connect(lambda: on_delete(self.entry.id))
        return menu

    def _open_menu(
        self,
        on_copy: Callable[[str], None],
        on_retry: Callable[[int], None],
        on_delete: Callable[[int], None],
    ) -> None:
        menu = self._build_menu(on_copy, on_retry, on_delete)
        menu.exec(self._more_btn.mapToGlobal(self._more_btn.rect().bottomLeft()))


# ----------------------------------------------------------------------
# Stat Card for Home metrics
# ----------------------------------------------------------------------


class StatCard(QFrame):
    """Clean metric card for Home right column."""

    def __init__(self, title: str, value: str, subtitle: str = "", icon: IconName | None = None) -> None:
        super().__init__()
        self.setObjectName("StatCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(6)

        # Header with optional icon
        header = QHBoxLayout()
        header.setSpacing(8)
        if icon:
            icon_widget = IconWidget(icon, 18, lambda: THEME.warning)
            header.addWidget(icon_widget)
        title_lbl = QLabel(title)
        title_lbl.setObjectName("StatTitle")
        header.addWidget(title_lbl)
        header.addStretch()
        layout.addLayout(header)

        # Big number
        value_lbl = QLabel(value)
        value_lbl.setObjectName("StatNumber")
        layout.addWidget(value_lbl)

        if subtitle:
            sub_lbl = QLabel(subtitle)
            sub_lbl.setObjectName("StatLabel")
            layout.addWidget(sub_lbl)


# ----------------------------------------------------------------------
# Dictionary Import Dialog
# ----------------------------------------------------------------------


class DictionaryImportDialog(QDialog):
    """Import words from .txt, .csv, .json or .srt files with deduplication."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Dictionary")
        self.setModal(True)
        self.resize(520, 420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        # Header
        title = QLabel("Import Words")
        title.setObjectName("DialogTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Supports .txt (one per line or comma-separated), .csv (first column or 'word' header), "
            ".json (array of strings or objects with 'word' key), and .srt subtitles "
            "(timecodes/numbers stripped)."
        )
        subtitle.setWordWrap(True)
        subtitle.setObjectName("DialogSubtitle")
        layout.addWidget(subtitle)

        # File picker
        file_row = QHBoxLayout()
        self.file_input = QLineEdit()
        self.file_input.setPlaceholderText("Select a file to import…")
        self.file_input.setReadOnly(True)
        file_row.addWidget(self.file_input, 1)
        browse_btn = QPushButton("Browse")
        browse_btn.setObjectName("SecondaryButton")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_file)
        file_row.addWidget(browse_btn)
        layout.addLayout(file_row)

        self.extract_words_cb = QCheckBox("Extract individual words from .srt dialogue")
        self.extract_words_cb.setChecked(True)
        self.extract_words_cb.setObjectName("ImportSrtWords")
        self.extract_words_cb.toggled.connect(lambda: self._reparse_current())
        layout.addWidget(self.extract_words_cb)

        self._current_path: str = ""

        # Preview area
        preview_label = QLabel("Preview (first 50 words):")
        preview_label.setObjectName("DialogPreviewLabel")
        layout.addWidget(preview_label)

        self.preview_area = QScrollArea()
        self.preview_area.setWidgetResizable(True)
        self.preview_area.setFixedHeight(200)
        self.preview_widget = QWidget()
        self.preview_layout = QVBoxLayout(self.preview_widget)
        self.preview_layout.setContentsMargins(8, 8, 8, 8)
        self.preview_layout.setSpacing(4)
        self.preview_layout.addStretch()
        self.preview_area.setWidget(self.preview_widget)
        layout.addWidget(self.preview_area, 1)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        self.import_btn = QPushButton("Import")
        self.import_btn.setObjectName("PrimaryButton")
        self.import_btn.setEnabled(False)
        self.import_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.import_btn)
        layout.addLayout(btn_row)

        self._parsed_words: list[str] = []

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Dictionary File", "", "Dictionary Files (*.txt *.csv *.json *.srt);;All Files (*)"
        )
        if path:
            self.file_input.setText(path)
            self._parse_file(path)

    def _reparse_current(self) -> None:
        if self._current_path:
            self._parse_file(self._current_path)

    def _parse_file(self, path: str) -> None:
        self._parsed_words = []
        ext = Path(path).suffix.lower()
        self._current_path = path

        try:
            if ext == ".txt":
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                # Split by lines or commas
                words = []
                for line in content.splitlines():
                    for part in line.split(","):
                        w = part.strip()
                        if w:
                            words.append(w)
                self._parsed_words = words

            elif ext == ".csv":
                with open(path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    if reader.fieldnames and "word" in [h.lower() for h in reader.fieldnames]:
                        word_col = next(h for h in reader.fieldnames if h.lower() == "word")
                        for row in reader:
                            w = row.get(word_col, "").strip()
                            if w:
                                self._parsed_words.append(w)
                    else:
                        # Use first column
                        f.seek(0)
                        reader = csv.reader(f)
                        for row in reader:
                            if row:
                                w = row[0].strip()
                                if w:
                                    self._parsed_words.append(w)

            elif ext == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, str):
                            w = item.strip()
                            if w:
                                self._parsed_words.append(w)
                        elif isinstance(item, dict) and "word" in item:
                            w = str(item["word"]).strip()
                            if w:
                                self._parsed_words.append(w)

            elif ext == ".srt":
                self._parsed_words = parse_srt_terms(
                    path, extract_words=self.extract_words_cb.isChecked()
                )

            else:
                raise ValueError(f"Unsupported file type: {ext or '(none)'}")

            # Deduplicate case-insensitively, preserve first casing
            seen = set()
            unique = []
            for w in self._parsed_words:
                key = w.lower()
                if key not in seen:
                    seen.add(key)
                    unique.append(w)
            self._parsed_words = unique

            self._refresh_preview()
            self.import_btn.setEnabled(len(self._parsed_words) > 0)

        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to parse file:\n{e}")
            self._parsed_words = []
            self.import_btn.setEnabled(False)

    def _refresh_preview(self) -> None:
        while self.preview_layout.count() > 1:
            item = self.preview_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for w in self._parsed_words[:50]:
            lbl = QLabel(w)
            lbl.setObjectName("PreviewWord")
            self.preview_layout.insertWidget(self.preview_layout.count() - 1, lbl)

        if len(self._parsed_words) > 50:
            more_lbl = QLabel(f"... and {len(self._parsed_words) - 50} more")
            more_lbl.setObjectName("PreviewMore")
            self.preview_layout.insertWidget(self.preview_layout.count() - 1, more_lbl)

    def get_words(self) -> list[str]:
        return self._parsed_words


# ----------------------------------------------------------------------
# Dictionary Row with hover Pin/Delete
# ----------------------------------------------------------------------


class DictionaryRow(QFrame):
    """Clean dictionary row with hover-reveal Pin/Delete actions."""

    def __init__(
        self,
        word: DictionaryWord,
        *,
        on_pin: Callable[[int], None],
        on_delete: Callable[[int], None],
    ) -> None:
        super().__init__()
        self.word = word
        self.setObjectName("RowCard")
        self.setMouseTracking(True)
        self._hover = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)

        # Word text
        word_lbl = QLabel(word.word)
        word_lbl.setObjectName("DictWord")
        layout.addWidget(word_lbl)

        # Category badge
        is_auto = word.category == "auto"
        tag_text = "Auto-Learned" if is_auto else "Custom"
        tag = QLabel(tag_text)
        tag.setObjectName("DictTag")
        tag.setProperty("category", "auto" if is_auto else "custom")
        layout.addWidget(tag)

        # Sparkle for auto-learned
        if is_auto:
            sparkle = QLabel("✦")
            sparkle.setObjectName("DictSparkle")
            layout.addWidget(sparkle)

        layout.addStretch()

        # Hover action buttons
        self._pin_btn = QPushButton()
        self._pin_btn.setFixedSize(28, 28)
        self._pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pin_btn.setVisible(False)
        self._pin_btn.setObjectName("DictActionBtn")
        self._pin_btn.setProperty("kind", "pin")
        # Pin icon (simplified - use pushpin-like)
        pin_lbl = QLabel("📌")
        pin_lbl.setStyleSheet("font-size: 12px;")
        pin_lbl.setParent(self._pin_btn)
        pin_lbl.move(8, 6)
        if is_auto:
            self._pin_btn.clicked.connect(lambda: on_pin(word.id))
        else:
            self._pin_btn.setEnabled(False)
        layout.addWidget(self._pin_btn)

        self._del_btn = QPushButton()
        self._del_btn.setFixedSize(28, 28)
        self._del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._del_btn.setVisible(False)
        self._del_btn.setObjectName("DictActionBtn")
        self._del_btn.setProperty("kind", "delete")
        del_icon = IconWidget(IconName.TRASH, 14, theme_icon_ink)
        del_icon.setParent(self._del_btn)
        del_icon.move(7, 7)
        self._del_btn.clicked.connect(lambda: on_delete(word.id))
        layout.addWidget(self._del_btn)

    def enterEvent(self, event) -> None:
        self._hover = True
        self._pin_btn.setVisible(True)
        self._del_btn.setVisible(True)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self._pin_btn.setVisible(False)
        self._del_btn.setVisible(False)
        self.update()
        super().leaveEvent(event)


# ----------------------------------------------------------------------
# Original TranscriptionCard (kept for compatibility)
# ----------------------------------------------------------------------


class TranscriptionCard(QFrame):
    """Editorial flat card for each 48-hour transcription with one-click Copy and 3-dot Retry menu."""

    def __init__(
        self,
        entry: TranscriptionEntry,
        *,
        on_copy: Callable[[str], None],
        on_retry: Callable[[int], None],
        on_delete: Callable[[int], None],
    ) -> None:
        super().__init__()
        self.entry = entry
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 14, 14)
        layout.setSpacing(8)

        # Header row: timestamp + app badge + status + Copy + 3-dot menu
        header = QHBoxLayout()
        header.setSpacing(8)

        meta = QLabel(f"{format_timestamp(entry.created_at)}  ·  {format_duration(entry.duration_ms)}")
        meta.setStyleSheet(f"font-size: 11.5px; color: {THEME.text_muted}; font-family: {THEME.font_mono};")
        header.addWidget(meta)

        if entry.target_app:
            app_badge = QLabel(entry.target_app.replace(".exe", ""))
            app_badge.setStyleSheet(
                f"font-size: 11px; color: {THEME.text_secondary}; background: {THEME.canvas}; "
                f"border: 1px solid {THEME.border}; border-radius: 5px; padding: 2px 7px;"
            )
            header.addWidget(app_badge)

        status_label = self._build_status_badge(entry.status)
        if status_label:
            header.addWidget(status_label)

        header.addStretch()

        if entry.display_text:
            copy_btn = QPushButton("Copy")
            copy_btn.setObjectName("SecondaryButton")
            copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            copy_btn.clicked.connect(lambda: self._handle_copy(copy_btn, on_copy))
            header.addWidget(copy_btn)
        elif entry.audio_path:
            retry_quick = QPushButton("Retry")
            retry_quick.setObjectName("PrimaryButton")
            retry_quick.setCursor(Qt.CursorShape.PointingHandCursor)
            retry_quick.clicked.connect(lambda: on_retry(entry.id))
            header.addWidget(retry_quick)

        # Three-dot menu (⋯)
        dots_btn = QPushButton("⋯")
        dots_btn.setObjectName("GhostIconButton")
        dots_btn.setFixedWidth(30)
        dots_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        dots_btn.clicked.connect(lambda: self._open_menu(dots_btn, on_copy, on_retry, on_delete))
        header.addWidget(dots_btn)

        layout.addLayout(header)

        # Main text body
        if entry.display_text:
            body = QLabel(entry.display_text)
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            body.setStyleSheet(f"font-size: 13.5px; line-height: 1.45; color: {THEME.text_primary};")
            layout.addWidget(body)
        else:
            fallback_msg = entry.error_message or "Audio saved locally. Click ⋯ → Retry Transcription to recover."
            body = QLabel(fallback_msg)
            body.setWordWrap(True)
            body.setStyleSheet(f"font-size: 12.5px; color: {THEME.text_secondary}; font-style: italic;")
            layout.addWidget(body)

        if entry.error_message and entry.display_text:
            note = QLabel(entry.error_message)
            note.setWordWrap(True)
            note.setStyleSheet(f"font-size: 11.5px; color: {THEME.warning};")
            layout.addWidget(note)

    @staticmethod
    def _handle_copy(btn: QPushButton, on_copy: Callable[[str], None]) -> None:
        parent_card = btn.parent()
        if isinstance(parent_card, TranscriptionCard):
            on_copy(parent_card.entry.display_text)
            btn.setText("Copied")

    @staticmethod
    def _build_status_badge(status: str) -> QLabel | None:
        mapping = {
            "cancelled": ("Cancelled · Audio Saved", THEME.warning, THEME.warning_subtle),
            "failed": ("Failed · Retry Available", THEME.recording, THEME.recording_subtle),
            "raw_only": ("Offline Raw · Retry Polish", THEME.warning, THEME.warning_subtle),
            "processing": ("Processing…", THEME.accent, THEME.accent_subtle),
        }
        if status not in mapping:
            return None
        text, fg, bg = mapping[status]
        badge = QLabel(text)
        badge.setStyleSheet(
            f"font-size: 11px; font-weight: 600; color: {fg}; background: {bg}; "
            f"border-radius: 5px; padding: 2px 8px;"
        )
        return badge

    def _open_menu(
        self,
        anchor: QPushButton,
        on_copy: Callable[[str], None],
        on_retry: Callable[[int], None],
        on_delete: Callable[[int], None],
    ) -> None:
        menu = QMenu(self)
        if self.entry.audio_path:
            act_retry = menu.addAction("Retry Transcription")
            act_retry.triggered.connect(lambda: on_retry(self.entry.id))
        if self.entry.clean_text:
            act_clean = menu.addAction("Copy Cleaned Text")
            act_clean.triggered.connect(lambda: on_copy(self.entry.clean_text))
        if self.entry.raw_text:
            act_raw = menu.addAction("Copy Raw Parakeet Output")
            act_raw.triggered.connect(lambda: on_copy(self.entry.raw_text))
        menu.addSeparator()
        act_del = menu.addAction("Delete Entry")
        act_del.triggered.connect(lambda: on_delete(self.entry.id))
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))


# ----------------------------------------------------------------------
# ShortcutRecorderButton (unchanged)
# ----------------------------------------------------------------------


class ShortcutRecorderButton(QPushButton):
    """Click to record any keyboard shortcut combo (e.g. Win+1, Alt+2, Ctrl+Space)."""

    shortcut_changed = Signal(str)

    def __init__(self, initial_shortcut: str) -> None:
        super().__init__(self._format_display(initial_shortcut))
        self.setObjectName("KeycapButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._shortcut = initial_shortcut
        self._recording = False
        self.clicked.connect(self._start_recording)

    def _start_recording(self) -> None:
        self._recording = True
        self.setProperty("recording", "true")
        self.style().unpolish(self)
        self.style().polish(self)
        self.setText("Press keys…")
        self.grabKeyboard()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self._recording:
            super().keyPressEvent(event)
            return

        key = event.key()
        mods = event.modifiers()
        parts: list[str] = []
        if mods & Qt.KeyboardModifier.ControlModifier:
            parts.append("ctrl")
        if mods & Qt.KeyboardModifier.AltModifier:
            parts.append("alt")
        if mods & Qt.KeyboardModifier.ShiftModifier:
            parts.append("shift")
        if mods & Qt.KeyboardModifier.MetaModifier:
            parts.append("win")

        key_name = self._qt_key_to_name(key)
        if key_name and key_name not in parts:
            parts.append(key_name)

        if not parts:
            return

        # Wait for a non-modifier trigger unless user explicitly taps Escape
        if key_name is None and key not in (Qt.Key.Key_Meta,):
            return

        spec = "+".join(parts)
        self._finish_recording(spec)

    def _finish_recording(self, spec: str) -> None:
        self.releaseKeyboard()
        self._recording = False
        self._shortcut = spec
        self.setProperty("recording", "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.setText(self._format_display(spec))
        self.shortcut_changed.emit(spec)

    @staticmethod
    def _format_display(spec: str) -> str:
        return " + ".join(p.upper() for p in spec.split("+") if p)

    @staticmethod
    def _qt_key_to_name(key: int) -> str | None:
        special = {
            Qt.Key.Key_Escape: "esc",
            Qt.Key.Key_Space: "space",
            Qt.Key.Key_Tab: "tab",
            Qt.Key.Key_Return: "enter",
            Qt.Key.Key_Enter: "enter",
            Qt.Key.Key_Backspace: "backspace",
            Qt.Key.Key_CapsLock: "capslock",
            Qt.Key.Key_QuoteLeft: "`",
        }
        if key in special:
            return special[key]
        if Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
            return str(key - Qt.Key.Key_0)
        if Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
            return chr(ord("a") + (key - Qt.Key.Key_A))
        if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F12:
            return f"f{key - Qt.Key.Key_F1 + 1}"
        return None