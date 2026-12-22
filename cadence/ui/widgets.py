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
    QPointF,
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
    QPalette,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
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

from cadence.config import THEME, ThemeMode

import html as _html


class RecoverIndicator(QProgressBar):
    """Flat 4px recovery bar: solid themed track + solid indigo chunk, fully self-painted.

    Subclasses QProgressBar for API compatibility, but paints every pixel itself
    (track first, then chunk) so the native style can never leave uninitialised
    black stripes or a shimmer behind, on paint or while scrolling.
    """

    HEIGHT = 4
    CHUNK_FRACTION = 0.28
    INDIGO = "#6366F1"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("RecoverBar")
        self.setRange(0, 0)  # indeterminate
        self.setTextVisible(False)
        self.setFixedHeight(self.HEIGHT)
        from PySide6.QtWidgets import QSizePolicy as _SP

        self.setSizePolicy(_SP.Policy.Expanding, _SP.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        # Explicit background so no uninitialised pixels can ever show as black.
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(self.track_color()))
        pal.setColor(QPalette.ColorRole.Base, QColor(self.track_color()))
        self.setPalette(pal)
        self._phase = 0.5  # start centred so the chunk is visible on the very first paint
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._advance)
        self._timer.start()

    @staticmethod
    def track_color() -> str:
        return "#3A332E" if THEME.mode == ThemeMode.WARM_ESPRESSO else "#E8E3DC"

    def _advance(self) -> None:
        self._phase = (self._phase + 0.025) % 1.0
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self.track_color()))
        p.drawRoundedRect(rect, 2.0, 2.0)
        chunk_w = max(20.0, rect.width() * self.CHUNK_FRACTION)
        span = rect.width() + chunk_w
        x = -chunk_w + self._phase * span
        chunk = QRectF(x, 0.0, chunk_w, rect.height()).intersected(rect)
        if not chunk.isEmpty():
            p.setBrush(QColor(self.INDIGO))
            p.drawRoundedRect(chunk, 2.0, 2.0)
        p.end()


def highlight_matches(text: str, query: str) -> tuple[str, int]:
    """Rich-text HTML for ``text`` with every case-insensitive match wrapped in a span.

    The original text is always HTML-escaped first (segment by segment), so angle
    brackets/quotes in transcripts can never break rendering. Returns
    ``(html, match_count)``; empty query -> escaped text and 0.
    """
    q = (query or "").strip()
    if not q:
        return _html.escape(text), 0
    if THEME.mode == ThemeMode.WARM_ESPRESSO:
        style = "background-color: #78561A; color: #FAF8F5; border-radius: 3px; padding: 0 2px;"
    else:
        style = "background-color: #FDE68A; color: #1C1917; border-radius: 3px; padding: 0 2px;"
    pattern = re.compile(re.escape(q), re.IGNORECASE)
    parts: list[str] = []
    last = 0
    count = 0
    for match in pattern.finditer(text):
        parts.append(_html.escape(text[last:match.start()]))
        parts.append(f'<span style="{style}">{_html.escape(match.group(0))}</span>')
        last = match.end()
        count += 1
    parts.append(_html.escape(text[last:]))
    return "".join(parts), count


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


def format_timestamp_parts(ts: float) -> tuple[str, str]:
    """("12:25 AM", "Yesterday") — the day line is "" for today so rows stay clean."""
    dt = datetime.fromtimestamp(ts)
    now = datetime.now()
    time_str = dt.strftime("%I:%M %p").lstrip("0")
    if dt.date() == now.date():
        return time_str, ""
    if dt.date() == (now.date() - timedelta(days=1)):
        return time_str, "Yesterday"
    return time_str, dt.strftime("%b %d").replace(" 0", " ")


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


class StyledComboBox(QComboBox):
    """QComboBox with a crisp painted chevron (never depends on a missing ::down-arrow image).

    The arrow is a 1.6 px stroked V drawn with QPainter in the current theme's ink, so it is
    visible in both Warm Cream and Warm Espresso and in frozen builds.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(40)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        ink = QColor(THEME.text_secondary if not self.hasFocus() else THEME.text_primary)
        pen = QPen(ink, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        cx = self.width() - 18.0
        cy = self.height() / 2.0
        path = QPainterPath()
        path.moveTo(cx - 5.0, cy - 2.5)
        path.lineTo(cx, cy + 2.5)
        path.lineTo(cx + 5.0, cy - 2.5)
        p.drawPath(path)
        p.end()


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


class FeedIconButton(QPushButton):
    """30 px rounded button that paints a crisp 16x16 outline glyph (1.6 px stroke, round caps).

    Glyphs are drawn with QPainter paths at device resolution, not scaled pixmaps or Unicode
    characters, so they stay sharp on every DPI and in both themes. ``kind`` is one of
    play / stop / copy / check / more.
    """

    SIZE = 30  # rounded hover button
    GLYPH = 16  # glyph box inside it
    STROKE = 1.6
    RADIUS = 8.0

    def __init__(self, kind: str, tooltip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._kind = kind
        self._emphasis = False  # Stop while audio plays: solid high-contrast chip
        self.setObjectName("FeedActionBtn")
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(tooltip)

    def kind(self) -> str:
        return self._kind

    def set_kind(self, kind: str, tooltip: str | None = None, emphasis: bool = False) -> None:
        self._kind = kind
        self._emphasis = emphasis
        if tooltip is not None:
            self.setToolTip(tooltip)
        self.update()

    def is_emphasis(self) -> bool:
        return self._emphasis

    def _ink(self) -> QColor:
        if self._emphasis:
            return QColor(THEME.accent_text)
        if self._kind == "check":
            return QColor(THEME.success)
        if self.underMouse() or self.isDown():
            return QColor(THEME.text_primary)
        return QColor(theme_icon_ink(active=True))

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        chip = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        if self._emphasis:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(THEME.accent))  # bold chip: never an empty beige circle
            p.drawRoundedRect(chip, self.RADIUS, self.RADIUS)
        elif self.isDown():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(THEME.border_strong))
            p.drawRoundedRect(chip, self.RADIUS, self.RADIUS)
        elif self.underMouse():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(THEME.surface_active))
            p.drawRoundedRect(chip, self.RADIUS, self.RADIUS)
        ink = self._ink()
        # 18x18 glyph box centred in the button
        g = self.GLYPH
        box = QRectF((self.width() - g) / 2.0, (self.height() - g) / 2.0, g, g)
        self._paint_glyph(p, box, ink)
        p.end()

    def _paint_glyph(self, p: QPainter, box: QRectF, ink: QColor) -> None:
        x, y, w, h = box.x(), box.y(), box.width(), box.height()
        pen = QPen(ink, self.STROKE)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        kind = self._kind
        if kind == "play":
            # Outline triangle (same 1.6 px weight as every other glyph), nudged right so it
            # looks optically centred.
            path = QPainterPath()
            path.moveTo(x + w * 0.30, y + h * 0.16)
            path.lineTo(x + w * 0.80, y + h * 0.50)
            path.lineTo(x + w * 0.30, y + h * 0.84)
            path.closeSubpath()
            p.drawPath(path)
        elif kind == "stop":
            side = w * 0.46
            rect = QRectF(x + (w - side) / 2, y + (h - side) / 2, side, side)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(ink)  # filled square
            p.drawRoundedRect(rect, 2.2, 2.2)
        elif kind == "copy":
            # Back page: an open L (top + left edges only), so its strokes never cross the front.
            r = 2.2
            bx0, by0, bx1, by1 = x + w * 0.22, y + h * 0.20, x + w * 0.60, y + h * 0.58
            back = QPainterPath()
            back.moveTo(bx0, by1 - r)
            back.lineTo(bx0, by0 + r)
            back.quadTo(bx0, by0, bx0 + r, by0)
            back.lineTo(bx1 - r, by0)
            p.drawPath(back)
            # Front page: filled with the hover background so it covers the L cleanly, then stroked.
            fx0, fy0, fx1, fy1 = x + w * 0.38, y + h * 0.38, x + w * 0.80, y + h * 0.80
            front = QPainterPath()
            front.addRoundedRect(QRectF(fx0, fy0, fx1 - fx0, fy1 - fy0), r, r)
            fill = QColor(THEME.surface_active) if self.underMouse() else QColor(THEME.surface)
            p.setBrush(fill)
            p.drawPath(front)
        elif kind == "check":
            path = QPainterPath()
            path.moveTo(x + w * 0.24, y + h * 0.54)
            path.lineTo(x + w * 0.43, y + h * 0.72)
            path.lineTo(x + w * 0.78, y + h * 0.30)
            p.drawPath(path)
        else:  # "more": three dots
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(ink)
            r = self.STROKE * 0.95
            for fx in (0.14, 0.50, 0.86):
                p.drawEllipse(QPointF(x + w * fx, y + h * 0.5), r, r)

    def enterEvent(self, event) -> None:
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.update()
        super().leaveEvent(event)


class HomeFeedCard(QFrame):
    """Wispr-style flat history row: timestamp top-left, transcript, fixed right action bar.

    Layout never changes on hover: the action bar always occupies ``ACTION_WIDTH`` px and
    only its opacity animates (0 -> 1), so moving the mouse over rows can't reflow text.
    """

    ACTION_WIDTH = 108
    TIME_WIDTH = 84

    def __init__(
        self,
        entry: TranscriptionEntry,
        *,
        on_copy: Callable[[str], None],
        on_retry: Callable[[int], None],
        on_delete: Callable[[int], None],
        on_play: Callable[[str], bool],
        on_toast: Callable[[str], None] | None = None,
        highlight_query: str = "",
    ) -> None:
        super().__init__()
        self.entry = entry
        self._highlight_query = highlight_query
        self.setObjectName("FeedRow")
        self.setMouseTracking(True)
        self._hover = False
        self._on_toast = on_toast
        self._playing = False
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(200)
        self._play_timer.timeout.connect(self._check_playback)

        content = QHBoxLayout(self)
        content.setSpacing(12)
        content.setContentsMargins(16, 14, 12, 14)

        # Left: timestamp only, pinned to the top (no app-name badge).
        time_str, day_str = format_timestamp_parts(entry.created_at)
        left_widget = QWidget()
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(1)
        meta = QLabel(time_str)
        meta.setObjectName("FeedMeta")
        left_col.addWidget(meta, 0, Qt.AlignmentFlag.AlignTop)
        if day_str:
            day = QLabel(day_str)
            day.setObjectName("FeedDay")
            left_col.addWidget(day, 0, Qt.AlignmentFlag.AlignTop)
        left_col.addStretch(1)
        left_widget.setFixedWidth(self.TIME_WIDTH)
        content.addWidget(left_widget, 0, Qt.AlignmentFlag.AlignTop)

        # Center: transcript text (flexible)
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(4)

        if entry.display_text:
            body = QLabel(entry.display_text)
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            body.setObjectName("FeedBody")
            if highlight_query.strip():
                body.setTextFormat(Qt.TextFormat.RichText)
                body.setText(highlight_matches(entry.display_text, highlight_query)[0])
        else:
            if entry.status == "processing":
                body = QWidget()
                body_layout = QVBoxLayout(body)
                body_layout.setContentsMargins(0, 0, 0, 0)
                body_layout.setSpacing(6)
                recovering = QLabel("Recovering transcription...")
                recovering.setObjectName("FeedRecoverLabel")
                body_layout.addWidget(recovering)
                self._recover_indicator = RecoverIndicator()
                body_layout.addWidget(self._recover_indicator)
            elif entry.status in ("cancelled", "failed"):
                body = QLabel(
                    'This transcription was dismissed. '
                    '<a href="recover" style="color:#6366F1; text-decoration:underline;">Recover</a>'
                )
                body.setObjectName("FeedRecover")
                body.setTextFormat(Qt.TextFormat.RichText)
                body.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
                body.setOpenExternalLinks(False)
                body.linkActivated.connect(lambda _href, eid=entry.id: on_retry(eid))
            else:
                fallback = entry.error_message or "Audio saved locally. Click ⋯ → Retry Transcription to recover."
                body = QLabel(fallback)
                body.setWordWrap(True)
                body.setObjectName("FeedBodyRaw")
        center_layout.addWidget(body)
        self._body = body

        if entry.error_message and entry.display_text:
            note = QLabel(entry.error_message)
            note.setWordWrap(True)
            note.setObjectName("FeedNote")
            center_layout.addWidget(note)
        center_layout.addStretch(1)
        content.addWidget(center_widget, 1)

        # Right: ALWAYS-reserved action bar (fixed 108 px); only its opacity changes.
        self._action_bar = QWidget()
        self._action_bar.setObjectName("FeedActions")
        self._action_bar.setFixedWidth(self.ACTION_WIDTH)
        self._action_bar.setFixedHeight(FeedIconButton.SIZE)
        policy = self._action_bar.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._action_bar.setSizePolicy(policy)
        action_layout = QHBoxLayout(self._action_bar)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(6)
        action_layout.addStretch(1)

        self._play_btn = FeedIconButton("play", "Play saved audio")
        self._play_btn.clicked.connect(lambda: self._toggle_play(on_play))
        action_layout.addWidget(self._play_btn)

        self._copy_btn = FeedIconButton("copy", "Copy transcript")
        self._copy_btn.clicked.connect(lambda: self._handle_copy(on_copy))
        action_layout.addWidget(self._copy_btn)

        self._more_btn = FeedIconButton("more", "More actions")
        self._more_btn.clicked.connect(lambda: self._open_menu(on_copy, on_retry, on_delete))
        action_layout.addWidget(self._more_btn)

        self._fade = QGraphicsOpacityEffect(self._action_bar)
        self._fade.setOpacity(0.0)
        self._action_bar.setGraphicsEffect(self._fade)
        self._fade_anim = QPropertyAnimation(self._fade, b"opacity", self)
        self._fade_anim.setDuration(120)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._action_bar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        content.addWidget(self._action_bar, 0, Qt.AlignmentFlag.AlignTop)

    # ---- hover: fade only, never relayout ---------------------------------

    def action_bar_revealed(self) -> bool:
        return self._hover or self._playing

    def _sync_action_bar(self) -> None:
        show = self.action_bar_revealed()
        self._action_bar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not show)
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._fade.opacity())
        self._fade_anim.setEndValue(1.0 if show else 0.0)
        self._fade_anim.start()

    def enterEvent(self, event) -> None:
        self._hover = True
        self._sync_action_bar()
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self._sync_action_bar()
        self.update()
        super().leaveEvent(event)

    # ---- actions -------------------------------------------------------------

    def _handle_copy(self, on_copy: Callable[[str], None]) -> None:
        if not self.entry.display_text:
            return
        on_copy(self.entry.display_text)
        # Brief check-mark confirmation on the button itself.
        self._copy_btn.set_kind("check", "Copied")
        QTimer.singleShot(1200, lambda: self._copy_btn.set_kind("copy", "Copy transcript"))

    def _set_playing_icon(self, playing: bool) -> None:
        """Play <-> Stop. While audio plays, Stop is a bold filled square on a solid chip."""
        self._playing = playing
        if playing:
            self._play_btn.set_kind("stop", "Stop playback", emphasis=True)
        else:
            self._play_btn.set_kind("play", "Play saved audio")
        self._sync_action_bar()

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
        self._value_lbl = value_lbl
        self._title = title
        layout.addWidget(value_lbl)

        if subtitle:
            sub_lbl = QLabel(subtitle)
            sub_lbl.setObjectName("StatLabel")
            layout.addWidget(sub_lbl)

    def set_value(self, value: str) -> None:
        self._value_lbl.setText(value)

    def value_text(self) -> str:
        return self._value_lbl.text()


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

        # Pill switch in a rounded row, same control as Settings.
        self.extract_words_cb = SmoothToggleSwitch(True)
        self.extract_words_cb.setObjectName("ImportSrtWords")
        self.extract_words_cb.toggled.connect(lambda: self._reparse_current())
        srt_row = QFrame()
        srt_row.setObjectName("ToggleRow")
        srt_h = QHBoxLayout(srt_row)
        srt_h.setContentsMargins(14, 10, 14, 10)
        srt_title = QLabel("Extract individual words from .srt dialogue")
        srt_title.setObjectName("ToggleTitle")
        srt_h.addWidget(srt_title, 1)
        srt_h.addWidget(self.extract_words_cb, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(srt_row)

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


def _looks_like_error(text: str) -> bool:
    """A word that is an error, not a term to keep: a mishearing rule written as "heard -> wrong"
    with no change, or an empty/one-letter entry. A user's own real words are never blocked."""
    if "->" in text:
        heard, _, written = text.partition("->")
        return not heard.strip() or not written.strip() or heard.strip().lower() == written.strip().lower()
    return len(text.strip()) < 2


class _DictIconButton(QPushButton):
    """28 px dictionary row action (Edit / Pin / Delete) drawing a crisp 15 px, 1.6 px-stroke icon."""

    def __init__(self, icon: IconName, tooltip: str, kind: str) -> None:
        super().__init__()
        self._icon = icon
        self.setFixedSize(28, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setObjectName("DictActionBtn")
        self.setProperty("kind", kind)
        self.setToolTip(tooltip)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)  # QSS draws the hover chip
        from cadence.ui.icons import crisp_ink, render_crisp_icon

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        color = THEME.recording if (self.property("kind") == "delete" and self.underMouse()) else crisp_ink()
        size = 15
        pm = render_crisp_icon(self._icon, size, color, 1.6, self.devicePixelRatioF())
        p.drawPixmap((self.width() - size) // 2, (self.height() - size) // 2, pm)
        p.end()


class DictionaryEditDialog(QDialog):
    """Wispr-style edit popup: one box for a word, two boxes with an arrow for a "heard -> write as" rule."""

    def __init__(self, word: str, on_save: Callable[[str], str | None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DictEditDialog")
        self._on_save = on_save
        self.is_rule = "->" in word
        self.setWindowTitle("Edit replacement" if self.is_rule else "Edit word")
        self.setModal(True)
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 22)
        layout.setSpacing(16)

        head = QHBoxLayout()
        title = QLabel("Edit replacement" if self.is_rule else "Edit word")
        title.setObjectName("DialogTitle")
        head.addWidget(title)
        head.addStretch()
        close = QPushButton("\u2715")
        close.setObjectName("DictActionBtn")
        close.setFixedSize(28, 28)
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.setToolTip("Close")
        close.clicked.connect(self.reject)
        head.addWidget(close)
        layout.addLayout(head)

        fields = QHBoxLayout()
        fields.setSpacing(12)
        if self.is_rule:
            heard, _, written = word.partition("->")
            self.heard_input = QLineEdit(heard.strip())
            self.heard_input.setPlaceholderText("When heard")
            self.write_input = QLineEdit(written.strip())
            self.write_input.setPlaceholderText("Write as")
            arrow = QLabel("\u2192")
            arrow.setObjectName("DialogSubtitle")
            for edit in (self.heard_input, self.write_input):
                edit.setObjectName("DictEditInput")
                edit.setMinimumHeight(38)
                edit.returnPressed.connect(self.accept_edit)
            fields.addWidget(self.heard_input, 1)
            fields.addWidget(arrow)
            fields.addWidget(self.write_input, 1)
            self._first = self.heard_input
        else:
            self.word_input = QLineEdit(word)
            self.word_input.setObjectName("DictEditInput")
            self.word_input.setMinimumHeight(38)
            self.word_input.returnPressed.connect(self.accept_edit)
            fields.addWidget(self.word_input, 1)
            self._first = self.word_input
        layout.addLayout(fields)

        self.error_label = QLabel("")
        self.error_label.setObjectName("DictEditError")
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.setObjectName("SecondaryButton")
        cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        self.save_button = QPushButton("Save changes")
        self.save_button.setObjectName("PrimaryButton")
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self.accept_edit)
        buttons.addWidget(cancel)
        buttons.addWidget(self.save_button)
        layout.addLayout(buttons)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._first.setFocus()
        self._first.selectAll()

    def value(self) -> str:
        if self.is_rule:
            return f"{' '.join(self.heard_input.text().split())} -> {' '.join(self.write_input.text().split())}"
        return " ".join(self.word_input.text().split())

    def accept_edit(self) -> str | None:
        """Validate and save. Returns the error text (dialog stays open) or None (saved and closed)."""
        if self.is_rule and not (self.heard_input.text().strip() and self.write_input.text().strip()):
            error = "Fill in both boxes."
        else:
            error = self._on_save(self.value())
        if error:
            self.error_label.setText(error)
            self.error_label.setVisible(True)
            return error
        self.accept()
        return None


class DictionaryRow(QFrame):
    """Dictionary row: word, category badge and hover actions (Edit / Pin / Delete).

    Edit opens a popup (click the pencil or double-click the row): one box for a word, two boxes with an
    arrow for a ``heard -> corrected`` rule. Enter or Save changes saves, Esc or Cancel closes.
    """

    def __init__(
        self,
        word: DictionaryWord,
        *,
        on_pin: Callable[[int], None],
        on_delete: Callable[[int], None],
        on_edit: Callable[[int, str], str | None] | None = None,
        highlight_query: str = "",
    ) -> None:
        super().__init__()
        self.word = word
        self._highlight_query = highlight_query
        self.setObjectName("RowCard")
        self.setMouseTracking(True)
        self._hover = False
        self._dialog: DictionaryEditDialog | None = None
        self._on_edit = on_edit

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)

        # A rule reads "heard \u2192 written", like Wispr; the stored value stays "heard -> written".
        shown = word.word.replace(" -> ", " \u2192 ")
        self._word_lbl = QLabel(shown)
        self._word_lbl.setObjectName("DictWord")
        if highlight_query.strip():
            self._word_lbl.setTextFormat(Qt.TextFormat.RichText)
            self._word_lbl.setText(highlight_matches(shown, highlight_query)[0])
        layout.addWidget(self._word_lbl)

        # Category badge
        is_auto = word.category == "auto"
        self._tag = QLabel("Auto-Learned" if is_auto else "Custom")
        self._tag.setObjectName("DictTag")
        self._tag.setProperty("category", "auto" if is_auto else "custom")
        layout.addWidget(self._tag)
        if getattr(word, "pinned", False):
            pin_tag = QLabel("Pinned")
            pin_tag.setObjectName("DictTag")
            pin_tag.setProperty("category", "auto")
            layout.addWidget(pin_tag)

        if is_auto:
            sparkle = QLabel("✦")
            sparkle.setObjectName("DictSparkle")
            layout.addWidget(sparkle)

        layout.addStretch()

        # Actions: Edit, Pin (auto-learned only), Delete
        self._edit_btn = _DictIconButton(IconName.EDIT, "Edit word", "edit")
        self._edit_btn.clicked.connect(self.begin_edit)
        self._edit_btn.setVisible(False)
        layout.addWidget(self._edit_btn)

        pinned = bool(getattr(word, "pinned", False))
        # A pin icon in the same style as Edit and Delete. A word that is an error can't be pinned.
        is_error = _looks_like_error(word.word)
        self._pin_btn = _DictIconButton(IconName.PIN, "Unpin" if pinned else "Pin to top", "pin")
        self._pin_btn.setVisible(False)
        if is_error and not pinned:
            self._pin_btn.setEnabled(False)
            self._pin_btn.setToolTip("This looks like an error, so it can't be pinned")
        self._pin_btn.clicked.connect(lambda: on_pin(word.id))
        layout.addWidget(self._pin_btn)
        self._pinned = pinned

        self._del_btn = _DictIconButton(IconName.TRASH, "Delete word", "delete")
        self._del_btn.setVisible(False)
        self._del_btn.clicked.connect(lambda: on_delete(word.id))
        layout.addWidget(self._del_btn)

    # ---- editing -----------------------------------------------------------

    def is_editing(self) -> bool:
        return self._dialog is not None and self._dialog.isVisible()

    def begin_edit(self) -> None:
        """Open the edit popup (non-blocking, parented to the window so a page refresh cannot delete it)."""
        if self._on_edit is None or self.is_editing():
            return
        self._dialog = DictionaryEditDialog(self.word.word, lambda text: self._on_edit(self.word.id, text), self.window())
        self._dialog.open()

    def cancel_edit(self) -> None:
        if self._dialog is not None:
            self._dialog.reject()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.begin_edit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    # ---- hover ---------------------------------------------------------------

    def _set_actions_visible(self, visible: bool) -> None:
        for btn in (self._edit_btn, self._pin_btn, self._del_btn):
            btn.setVisible(visible)

    def enterEvent(self, event) -> None:
        self._hover = True
        self._set_actions_visible(True)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self._set_actions_visible(False)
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
            if entry.status == "processing":
                recovering = QLabel("Recovering transcription...")
                recovering.setObjectName("FeedRecoverLabel")
                layout.addWidget(recovering)
                layout.addWidget(RecoverIndicator())
            elif entry.status in ("cancelled", "failed"):
                body = QLabel(
                    'This transcription was dismissed. '
                    '<a href="recover" style="color:#6366F1; text-decoration:underline;">Recover</a>'
                )
                body.setTextFormat(Qt.TextFormat.RichText)
                body.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
                body.setOpenExternalLinks(False)
                body.linkActivated.connect(lambda _href, eid=entry.id: on_retry(eid))
                body.setStyleSheet("font-size: 12.5px; color: #57534E;")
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
    """Click, then press a key combination to rebind a shortcut.

    * Click -> capture mode: "Press new shortcut…" with a highlighted border.
    * A combination is checked by ``validator`` (returns an error message or None); a valid
      one is emitted through ``shortcut_changed`` and shown, an invalid one through
      ``shortcut_rejected`` (capture continues so another try is immediate).
    * Esc cancels capture, unless ``allow_escape`` (the Cancel action itself binds Esc; click
      the button again or click elsewhere to leave capture there).
    """

    shortcut_changed = Signal(str)
    shortcut_rejected = Signal(str)

    PROMPT = "Press new shortcut..."
    _MODIFIER_KEYS = None  # filled lazily (needs Qt enums)

    def __init__(
        self,
        initial_shortcut: str,
        *,
        allow_escape: bool = False,
        validator: Callable[[str], str | None] | None = None,
        on_capture_started: Callable[[], None] | None = None,
        on_capture_stopped: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(self._format_display(initial_shortcut))
        self._recording = False  # before any setter that can dispatch event()
        self.setObjectName("KeycapButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Click, then press the new key combination")
        self._shortcut = initial_shortcut
        self._recording = False
        self._allow_escape = allow_escape
        self._validator = validator
        self._on_capture_started = on_capture_started
        self._on_capture_stopped = on_capture_stopped
        self.clicked.connect(self._on_clicked)

    # ---- public API --------------------------------------------------------

    def shortcut(self) -> str:
        return self._shortcut

    def is_recording(self) -> bool:
        return self._recording

    def set_shortcut(self, spec: str) -> None:
        """Show ``spec`` without emitting a change (used to sync other copies of this button)."""
        self._shortcut = spec
        if not self._recording:
            self.setText(self._format_display(spec))

    def cancel_recording(self) -> None:
        if not self._recording:
            return
        self._stop_capture()
        self.setText(self._format_display(self._shortcut))

    # ---- capture ------------------------------------------------------------

    def _on_clicked(self) -> None:
        if self._recording:  # second click leaves capture
            self.cancel_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        self._recording = True
        self.setProperty("recording", "true")
        self.style().unpolish(self)
        self.style().polish(self)
        self.setText(self.PROMPT)
        self.setFocus()
        self.grabKeyboard()
        if self._on_capture_started is not None:
            self._on_capture_started()

    def _stop_capture(self) -> None:
        self._recording = False
        self.releaseKeyboard()
        if self._on_capture_stopped is not None:
            self._on_capture_stopped()
        self.setProperty("recording", "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def focusOutEvent(self, event) -> None:
        if self._recording:
            self.cancel_recording()
        super().focusOutEvent(event)

    def focusNextPrevChild(self, next_: bool) -> bool:
        return False if self._recording else super().focusNextPrevChild(next_)

    def event(self, ev) -> bool:
        # Let Tab / Esc reach keyPressEvent instead of moving focus or closing the dialog.
        if getattr(self, "_recording", False) and ev.type() == QEvent.Type.ShortcutOverride:
            ev.accept()
            return True
        return super().event(ev)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self._recording:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta, Qt.Key.Key_AltGr):
            self.setText(self._format_display("+".join(self._modifier_parts(event) + [""])) + " …")
            return  # modifier alone: wait for the main key
        name = self._key_name(event)
        mods = self._modifier_parts(event)
        if name == "esc" and not mods and not self._allow_escape:
            self.cancel_recording()  # Esc = cancel capture
            event.accept()
            return
        if not name:
            self.shortcut_rejected.emit("That key can't be used as a shortcut.")
            event.accept()
            return
        spec = "+".join([*mods, name])
        error = self._validator(spec) if self._validator else None
        if error:
            self.setText(self.PROMPT)
            self.shortcut_rejected.emit(error)
            event.accept()
            return
        self._stop_capture()
        self._shortcut = spec
        self.setText(self._format_display(spec))
        self.shortcut_changed.emit(spec)
        event.accept()

    @staticmethod
    def _modifier_parts(event: QKeyEvent) -> list[str]:
        mods = event.modifiers()
        parts: list[str] = []
        # Windows reports AltGr as GroupSwitchModifier (often instead of
        # ControlModifier|AltModifier), which made Ctrl+Alt+<key> impossible to record.
        # AltGr IS Ctrl+Alt on Windows, so fold it in explicitly.
        group_switch = bool(mods & Qt.KeyboardModifier.GroupSwitchModifier)
        if mods & Qt.KeyboardModifier.ControlModifier or group_switch:
            parts.append("ctrl")
        if mods & Qt.KeyboardModifier.AltModifier or group_switch:
            parts.append("alt")
        if mods & Qt.KeyboardModifier.ShiftModifier:
            parts.append("shift")
        if mods & Qt.KeyboardModifier.MetaModifier:
            parts.append("win")
        return parts

    @classmethod
    def _key_name(cls, event: QKeyEvent) -> str | None:
        """Name of the pressed (non-modifier) key. The native virtual-key is preferred: Qt
        reports Shift+2 as '@' on some layouts, but the VK is always the physical '2'."""
        from cadence.core.hotkeys import vk_to_key_name

        vk = int(event.nativeVirtualKey() or 0)
        if vk:
            name = vk_to_key_name(vk)
            if name:
                return name
        return cls._qt_key_to_name(event.key())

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
