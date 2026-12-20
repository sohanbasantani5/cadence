"""Frameless, always-on-top floating recording capsule with live waveform meter and interactive controls."""

from __future__ import annotations

import logging
import sys
from typing import Callable

from PySide6.QtCore import (
    Qt,
    QTimer,
    QRectF,
    QParallelAnimationGroup,
    QPropertyAnimation,
    QVariantAnimation,
    QEasingCurve,
    QPoint,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QCursor,
    QMouseEvent,
    QRegion,
)
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cadence.config import THEME, ui_font_family
from cadence.ui.icons import IconName, IconWidget


_LOG = logging.getLogger("cadence.pill")

# Windows extended window style: WS_EX_NOACTIVATE = 0x08000000
# Prevents the window from stealing focus when shown/activated
WS_EX_NOACTIVATE = 0x08000000
WM_MOUSEACTIVATE = 0x0021
MA_NOACTIVATE = 3


def mouse_activate_reply(msg_id: int) -> int | None:
    """Answer WM_MOUSEACTIVATE with MA_NOACTIVATE so clicks never steal focus."""
    return MA_NOACTIVATE if msg_id == WM_MOUSEACTIVATE else None


def _native_msg_id(event_type, message) -> int | None:
    """Extract the Win32 message id from a Qt nativeEvent payload."""
    if sys.platform != "win32" or bytes(event_type) != b"windows_generic_MSG":
        return None
    try:
        from ctypes import wintypes

        return int(wintypes.MSG.from_address(int(message)).message)
    except Exception:
        return None


def qcolor(value: str, alpha: int | None = None) -> QColor:
    """Theme token -> QColor. Accepts "#RRGGBB" and CSS "rgba(r, g, b, a)".

    ``QColor("rgba(...)")`` is *invalid* in Qt and paints solid black, which caused the
    black hover/press circles on the pill buttons. ``alpha`` (0-255) overrides opacity.
    """
    text = value.strip()
    if text.startswith("rgba(") and text.endswith(")"):
        parts = [x.strip() for x in text[5:-1].split(",")]
        r, g, b = (int(float(x)) for x in parts[:3])
        a = float(parts[3]) if len(parts) > 3 else 1.0
        color = QColor(r, g, b, int(round(a * 255)) if a <= 1.0 else int(a))
    else:
        color = QColor(text)
    if alpha is not None:
        color.setAlpha(alpha)
    return color


class FloatingPill(QWidget):
    """Compact non-activating recording capsule.

    * Left ✕ cancels (audio kept for Retry), right ✓ finishes; 16-bar live wave between.
    * ``live_preview`` mode adds a rounded text card (max 340x120) above the capsule that
      auto-scrolls so the newest words stay visible.
    * Enter: 140 ms fade + 8 px rise (OutCubic). Exit: 110 ms fade + drop (InCubic).
    * Never takes focus: WS_EX_NOACTIVATE, WA_ShowWithoutActivating and
      WM_MOUSEACTIVATE -> MA_NOACTIVATE.
    """

    cancel_clicked = Signal()
    finish_clicked = Signal()
    position_dragged = Signal(object)  # (x, y) offset from the screen's top-left, saved by the app
    edge_selected = Signal(str)  # "bottom" | "top" | "left" | "right" for the Settings selector

    PILL_W = 248
    PILL_H = 42
    PREVIEW_W = 340
    PREVIEW_LINES_MIN = 2  # compact default: two lines
    PREVIEW_LINES_MAX = 3  # hard cap: three lines, then the text scrolls instead of growing
    PREVIEW_GAP = 8
    PREVIEW_PAD = 12
    SLIDE_PX = 8
    BOTTOM_MARGIN = 24
    EDGE_MARGIN = 16  # inset used by Top/Left/Right-Center docks
    SNAP_PX = 70  # dropped within this distance of an edge center -> magnetic snap

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._recording_width = self.PILL_W
        self._recording_height = self.PILL_H
        self._status_width = 260
        self._status_height = 44
        self.setFixedSize(self._recording_width, self._recording_height)
        self._apply_noactivate()

        self._state = "hidden"  # hidden | recording | processing | done | notice | error
        self._title = ""
        self._subtitle = ""
        self._levels: list[float] = [0.08] * 16
        self._smoothed_levels: list[float] = [0.08] * 16
        self._level_peak = 0.35  # adaptive gain reference (decays slowly)
        self._pulse_phase = 0
        self._pill_mode = "dynamic"  # "dynamic" (wave only) or "live_preview"
        self._preview_text = ""
        self._preview_hint = False
        self._saved_offset: tuple[int, int] | None = None
        self._drag_from: QPoint | None = None
        self._dragging = False
        self._docked_edge: str | None = None  # "top" | "bottom" | "left" | "right" | None
        self._preview_h = self.preview_box_height(self.PREVIEW_LINES_MIN)
        self._scroll = 0.0
        self._scroll_anim = QVariantAnimation(self)
        self._scroll_anim.setDuration(220)
        self._scroll_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll_anim.valueChanged.connect(self._on_scroll_value)

        # Enter/exit: opacity + small vertical slide, run together.
        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._slide_anim = QPropertyAnimation(self, b"pos", self)
        self._motion = QParallelAnimationGroup(self)
        self._motion.addAnimation(self._fade_anim)
        self._motion.addAnimation(self._slide_anim)
        self._fade_direction = "in"
        self._motion.finished.connect(self._on_fade_finished)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide_pill)

        # 60 FPS animation timer for the wave / processing pulse
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._tick_animation)

        self._cancel_btn = _PillIconButton(IconName.CLOSE, self, tooltip="Cancel (audio kept for Retry)")
        self._cancel_btn.clicked.connect(self.cancel_clicked.emit)
        self._cancel_btn.hide()
        self._finish_btn = _PillIconButton(IconName.CHECK, self, tooltip="Finish & transcribe")
        self._finish_btn.clicked.connect(self.finish_clicked.emit)
        self._finish_btn.hide()
        # Decorative children must never swallow middle-capsule mouse events:
        # only the ✕/✓ buttons are interactive; everything else is transparent
        # to the mouse so press/move/release always reach the drag handler.
        for child in self.findChildren(QWidget):
            if child not in (self._cancel_btn, self._finish_btn):
                child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._cancel_btn.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self._finish_btn.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setMouseTracking(True)

    # ---- mode + preview ------------------------------------------------

    def set_pill_mode(self, mode: str) -> None:
        """'dynamic' (Wave Only) or 'live_preview' (Wave + Live Preview)."""
        self._pill_mode = "live_preview" if mode == "live_preview" else "dynamic"
        if self._state == "recording":
            self._apply_geometry(animate=False)
        self.update()

    def _preview_active(self) -> bool:
        return self._state == "recording" and self._pill_mode == "live_preview"

    def _recording_size(self) -> tuple[int, int]:
        if self._pill_mode == "live_preview":
            return self.PREVIEW_W, self._preview_h + self.PREVIEW_GAP + self.PILL_H
        return self.PILL_W, self.PILL_H

    def _preview_font(self) -> QFont:
        font = QFont(ui_font_family(), 10)
        font.setWeight(QFont.Weight.Medium)
        return font

    def _preview_line_height(self) -> float:
        return QFontMetricsF(self._preview_font()).lineSpacing()

    def preview_box_height(self, lines: int) -> int:
        """Pixel height of the preview card for ``lines`` text lines (padding included)."""
        return int(round(self._preview_line_height() * lines + 2 * self.PREVIEW_PAD))

    def preview_max_height(self) -> int:
        """Largest the preview card ever gets: 3 lines. Anything longer scrolls inside it."""
        return self.preview_box_height(self.PREVIEW_LINES_MAX)

    def _preview_text_height(self, text: str) -> float:
        width = self.PREVIEW_W - 2 * self.PREVIEW_PAD
        rect = QFontMetricsF(self._preview_font()).boundingRect(
            QRectF(0, 0, width, 100000), int(Qt.TextFlag.TextWordWrap), text
        )
        return rect.height()

    def set_preview_text(self, text: str, is_hint: bool = False) -> None:
        """Live Preview: latest rolling transcript; ``is_hint`` shows a muted status line."""
        self._preview_text = text
        self._preview_hint = is_hint
        if not self._preview_active():
            return
        shown = text or "Listening…"
        text_h = self._preview_text_height(shown)
        # Grow from 2 lines up to 3 lines, never taller. Beyond that the text scrolls.
        wanted = max(self.preview_box_height(self.PREVIEW_LINES_MIN), int(text_h) + 2 * self.PREVIEW_PAD)
        box_h = min(self.preview_max_height(), wanted)
        if box_h != self._preview_h:
            self._preview_h = box_h
            self._apply_geometry(animate=False)
        # Auto-scroll smoothly so the newest words are always in view.
        target = max(0.0, text_h - (self._preview_h - 2 * self.PREVIEW_PAD))
        if abs(target - self._scroll) > 0.5:
            self._scroll_anim.stop()
            self._scroll_anim.setStartValue(float(self._scroll))
            self._scroll_anim.setEndValue(float(target))
            self._scroll_anim.start()
        self.update()

    def preview_scroll_target(self) -> float:
        """Where the preview is scrolling to (tests / debugging)."""
        end = self._scroll_anim.endValue()
        return float(end) if self._scroll_anim.state() == QVariantAnimation.State.Running and end is not None else self._scroll

    def _on_scroll_value(self, value) -> None:
        self._scroll = float(value)
        self.update()

    # ---- geometry -------------------------------------------------------

    def _preview_below(self) -> bool:
        """Live Preview hangs BELOW the capsule when docked at Top-Center (never off-screen)."""
        return getattr(self, "_docked_edge", None) == "top"

    def _pill_rect(self) -> QRectF:
        """The capsule itself. Live Preview normally sits above it; docked top, below it."""
        if self._preview_active():
            x = (self.width() - self.PILL_W) / 2.0
            y = 0.0 if self._preview_below() else float(self.height() - self.PILL_H)
            return QRectF(x, y, self.PILL_W, self.PILL_H)
        return QRectF(0, 0, self.width(), self.height())

    def _preview_rect(self) -> QRectF:
        y = float(self.PILL_H + self.PREVIEW_GAP) if self._preview_below() else 0.0
        return QRectF(0, y, self.PREVIEW_W, self._preview_h)

    def _target_pos(self) -> QPoint:
        """Where the pill rests: the saved drag offset if any, else bottom-center.

        A saved spot is clamped to the monitor it is shown on, so a disconnected or smaller
        monitor can never leave the pill off-screen.
        """
        screen = QApplication.primaryScreen()
        if not screen:
            return self.pos()
        geo = screen.availableGeometry()
        if self._saved_offset is not None:
            x = geo.x() + self._saved_offset[0]
            y = geo.y() + self._saved_offset[1]
            return self._clamp_to(geo, x, y)
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - self.BOTTOM_MARGIN
        return QPoint(x, y)

    def _clamp_to(self, geo, x: int, y: int) -> QPoint:
        x = max(geo.x(), min(x, geo.x() + geo.width() - self.width()))
        y = max(geo.y(), min(y, geo.y() + geo.height() - self.height()))
        return QPoint(int(x), int(y))

    # ---- draggable pill -------------------------------------------------

    def _edge_center_pos(self, edge: str, geo) -> QPoint:
        w, h = self.width(), self.height()
        if edge == "bottom":
            return QPoint(geo.x() + (geo.width() - w) // 2, geo.y() + geo.height() - h - self.BOTTOM_MARGIN)
        if edge == "top":
            return QPoint(geo.x() + (geo.width() - w) // 2, geo.y() + self.EDGE_MARGIN)
        if edge == "left":
            return QPoint(geo.x() + self.EDGE_MARGIN, geo.y() + (geo.height() - h) // 2)
        return QPoint(geo.x() + geo.width() - w - self.EDGE_MARGIN, geo.y() + (geo.height() - h) // 2)

    def _edge_for_pos(self, pos: QPoint, geo) -> str | None:
        """Edge whose center is within SNAP_PX of ``pos`` (its near edge + both axes), else None."""
        w, h = self.width(), self.height()
        cx, cy = pos.x() + w // 2, pos.y() + h // 2
        gcx, gcy = geo.x() + geo.width() // 2, geo.y() + geo.height() // 2
        near_x, near_y = abs(cx - gcx) <= self.SNAP_PX, abs(cy - gcy) <= self.SNAP_PX
        if near_x and abs(pos.y() - geo.y()) <= self.SNAP_PX:
            return "top"
        if near_x and abs((pos.y() + h) - (geo.y() + geo.height())) <= self.SNAP_PX + self.BOTTOM_MARGIN:
            return "bottom"
        if near_y and abs(pos.x() - geo.x()) <= self.SNAP_PX:
            return "left"
        if near_y and abs((pos.x() + w) - (geo.x() + geo.width())) <= self.SNAP_PX:
            return "right"
        return None

    def snap_to_edges(self, pos: QPoint, geo) -> tuple[QPoint, str | None]:
        """Magnetic 4-edge snap on drop; otherwise the exact dropped spot, clamped on-screen."""
        edge = self._edge_for_pos(pos, geo)
        if edge is not None:
            return self._edge_center_pos(edge, geo), edge
        return self._clamp_to(geo, pos.x(), pos.y()), None

    def set_saved_offset(self, offset: tuple[int, int] | None) -> None:
        """Apply a saved offset (from the database) relative to the primary screen's top-left."""
        self._saved_offset = None if offset is None else (int(offset[0]), int(offset[1]))
        if self._saved_offset is not None:
            screen = QApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                saved = QPoint(geo.x() + self._saved_offset[0], geo.y() + self._saved_offset[1])
                self._docked_edge = self._edge_for_pos(saved, geo)
        else:
            self._docked_edge = None
        if self.isVisible() or self._state != "hidden":
            self._update_mask()
            self.move(self._target_pos())
            self.update()

    def saved_offset(self) -> tuple[int, int] | None:
        return self._saved_offset

    def reset_position(self) -> None:
        """Forget the custom spot and return to bottom-center."""
        self._saved_offset = None
        self._docked_edge = None
        self._update_mask()
        self.position_bottom_center()
        self.update()

    def _drag_zone(self, pos: QPoint) -> bool:
        """True when the point is on the capsule body, away from the ✕ and ✓ buttons."""
        pill = self._pill_rect()
        if not pill.contains(pos):
            return False
        for btn in (self._cancel_btn, self._finish_btn):
            if btn.isVisible() and btn.geometry().adjusted(-4, -4, 4, 4).contains(pos):
                return False
        return True

    def move_to_edge(self, edge: str) -> None:
        """Snap to a named edge center (Settings Bottom/Top/Left/Right selector)."""
        edge = str(edge).lower()
        if edge not in ("bottom", "top", "left", "right"):
            edge = "bottom"
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        pos = self._edge_center_pos(edge, geo)
        self._motion.stop()  # enter/exit slide must not fight an explicit dock move
        self.setWindowOpacity(1.0)
        self._docked_edge = edge
        self.move(pos)
        self._saved_offset = (pos.x() - geo.x(), pos.y() - geo.y())
        self._update_mask()
        self.update()
        self.edge_selected.emit(edge)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_zone(event.position().toPoint()):
            self._motion.stop()  # grabbing the capsule cancels any enter-slide
            self.setWindowOpacity(1.0)
            self._drag_from = event.globalPosition().toPoint() - self.pos()
            self._dragging = False
            # Grab the mouse so fast moves outside the capsule keep dragging
            # (a Tool/NoActivate window otherwise loses move events mid-drag on Windows).
            self.grabMouse()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        # Hover zones first: the outer 20 % of the capsule lights up its button.
        pill = self._pill_rect()
        x = event.position().x()
        inside = pill.contains(event.position())
        self._cancel_btn.set_hover(inside and x < pill.left() + pill.width() * 0.2)
        self._finish_btn.set_hover(inside and x > pill.right() - pill.width() * 0.2)
        if getattr(self, "_drag_from", None) is not None and event.buttons() & Qt.MouseButton.LeftButton:
            target = event.globalPosition().toPoint() - self._drag_from
            if not self._dragging and (target - self.pos()).manhattanLength() < 4:
                return  # a click, not a drag
            self._dragging = True
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            screen = QApplication.screenAt(target) or QApplication.primaryScreen()
            geo = screen.availableGeometry()
            self.move(self._clamp_to(geo, target.x(), target.y()))
            event.accept()
            return
        # Middle waveform capsule = drag handle (✕/✓ children keep their own cursors).
        if inside and self._drag_zone(event.position().toPoint()):
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        elif not self._dragging:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if getattr(self, "_drag_from", None) is not None:
            self._drag_from = None
            self.releaseMouse()
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            if self._dragging:
                self._dragging = False
                screen = QApplication.screenAt(self.geometry().center()) or QApplication.primaryScreen()
                geo = screen.availableGeometry()
                snapped, edge = self.snap_to_edges(self.pos(), geo)
                self._docked_edge = edge
                self.move(snapped)
                self._update_mask()
                self.update()
                pos = self.pos()
                self._saved_offset = (pos.x() - geo.x(), pos.y() - geo.y())
                self.position_dragged.emit(self._saved_offset)
                if edge is not None:
                    self.edge_selected.emit(edge)  # Settings selector reflects the dock
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def position_bottom_center(self) -> None:
        self.move(self._target_pos())

    def _apply_geometry(self, animate: bool) -> None:
        if self._state == "recording":
            size = self._recording_size()
        else:
            size = (self._status_width, self._status_height)
        self.setFixedSize(*size)
        self._update_mask()
        if not animate:
            self._slide_anim.stop()
            self.position_bottom_center()
        self._place_buttons()

    def _update_mask(self) -> None:
        """Clicks outside the visible card/capsule pass through to the app beneath."""
        if self._preview_active():
            region = QRegion(self._preview_rect().toRect()) | QRegion(self._pill_rect().toRect())
            self.setMask(region)
        else:
            self.clearMask()

    def _place_buttons(self) -> None:
        pill = self._pill_rect()
        size = self._cancel_btn.width()
        y = int(pill.center().y() - size / 2)
        self._cancel_btn.move(int(pill.left() + 8), y)
        self._finish_btn.move(int(pill.right() - 8 - size), y)

    # ---- state machine ---------------------------------------------------

    def set_state(self, state: str, title: str = "", subtitle: str = "") -> None:
        """Update the pill; any non-hidden state is guaranteed to end fully visible.

        A pill that is already showing changes in place (no re-fade flicker between
        Listening -> Transcribing -> Pasted); a hidden pill fades + rises in.
        """
        _LOG.info("pill.set_state(state=%r, title=%r, subtitle=%r)", state, title, subtitle)
        self._hide_timer.stop()
        was_shown = self.isVisible() and self._state != "hidden" and self._fade_direction == "in"
        self._state = state
        self._title = title
        self._subtitle = subtitle

        if state == "hidden":
            self._anim_timer.stop()
            self._cancel_btn.hide()
            self._finish_btn.hide()
            self._fade_out_and_hide()
            return

        if state == "recording":
            self._preview_text, self._preview_hint = "", False
            self._preview_h = self.preview_box_height(self.PREVIEW_LINES_MIN)
            self._scroll_anim.stop()
            self._scroll = 0.0
            self._level_peak = 0.35
            self._anim_timer.start()
            self._cancel_btn.show()
            self._finish_btn.show()
        elif state == "processing":
            self._anim_timer.start()
            self._cancel_btn.hide()
            self._finish_btn.hide()
        else:  # done, notice, error
            self._anim_timer.stop()
            self._cancel_btn.hide()
            self._finish_btn.hide()
            self._hide_timer.start(2400 if state == "done" else 3400)

        self._apply_geometry(animate=not was_shown)
        if was_shown:
            self._motion.stop()
            self.setWindowOpacity(1.0)
            self.update()
            return

        target = self._target_pos()
        self._motion.stop()
        self._fade_direction = "in"
        self.move(target + QPoint(0, self.SLIDE_PX))
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()
        self._apply_noactivate()
        self._run_motion(140, QEasingCurve.Type.OutCubic, 0.0, 1.0, target + QPoint(0, self.SLIDE_PX), target)
        # Safety net: if the animation is interrupted, force full opacity.
        QTimer.singleShot(220, self._ensure_visible)
        self.update()

    def set_pill_state(self, state: str, title: str = "", subtitle: str = "") -> None:
        """Alias used by the bridge/controller (kept for API compatibility)."""
        self.set_state(state, title, subtitle)

    def _run_motion(self, ms: int, curve, opacity_from: float, opacity_to: float, pos_from: QPoint, pos_to: QPoint) -> None:
        for anim in (self._fade_anim, self._slide_anim):
            anim.setDuration(ms)
            anim.setEasingCurve(curve)
        self._fade_anim.setStartValue(opacity_from)
        self._fade_anim.setEndValue(opacity_to)
        self._slide_anim.setStartValue(pos_from)
        self._slide_anim.setEndValue(pos_to)
        self._motion.start()

    def _ensure_visible(self) -> None:
        if self._state != "hidden" and self.isVisible() and self.windowOpacity() < 1.0:
            self._motion.stop()
            self.setWindowOpacity(1.0)
            self.position_bottom_center()
            self.update()

    def _apply_noactivate(self) -> None:
        """(Re-)apply WS_EX_NOACTIVATE once the native window exists / is shown."""
        if sys.platform != "win32":
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            exstyle = ctypes.windll.user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
            if not exstyle & WS_EX_NOACTIVATE:
                ctypes.windll.user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_NOACTIVATE)
                _LOG.info("pill WS_EX_NOACTIVATE applied (hwnd=%s)", hwnd)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("pill WS_EX_NOACTIVATE could not be applied: %s", exc)

    def nativeEvent(self, event_type, message):
        reply = mouse_activate_reply(_native_msg_id(event_type, message) or 0)
        if reply is not None:
            return True, reply
        return super().nativeEvent(event_type, message)

    def _stop_fade(self) -> None:
        self._motion.stop()

    def hide_pill(self) -> None:
        """Auto-hide path — routes through set_state so the transition is logged."""
        self.set_state("hidden", "", "")

    def _fade_out_and_hide(self) -> None:
        """Exit is shorter and quieter than enter: 110 ms fade + small drop."""
        self._motion.stop()
        self._fade_direction = "out"
        if not self.isVisible():
            self.hide()
            return
        start = self.pos()
        self._run_motion(110, QEasingCurve.Type.InCubic, self.windowOpacity(), 0.0, start, start + QPoint(0, self.SLIDE_PX))

    def _on_fade_finished(self) -> None:
        if self._fade_direction == "out":
            if self._state == "hidden":
                self.hide()
        elif self._state != "hidden":
            self.setWindowOpacity(1.0)
            self.update()

    # ---- wave levels -------------------------------------------------------

    def set_levels(self, levels: list[float]) -> None:
        """Fast attack / slow release smoothing + adaptive gain so soft speech is visible."""
        if len(levels) >= 16:
            for i in range(16):
                cur, new = self._smoothed_levels[i], float(levels[i])
                self._smoothed_levels[i] = cur + (new - cur) * (0.55 if new > cur else 0.18)
            peak = max(self._smoothed_levels)
            # Adaptive reference: jumps up to loud input, relaxes over ~2 s, never below 0.35.
            self._level_peak = max(0.35, peak, self._level_peak * 0.985)
        self.update()

    def display_level(self, index: int) -> float:
        """0..1 height for bar ``index`` after adaptive gain and the idle floor."""
        level = self._smoothed_levels[index] / self._level_peak
        return float(min(1.0, max(0.08, level)))

    def _tick_animation(self) -> None:
        self._pulse_phase = (self._pulse_phase + 1) % 96
        self.update()

    # ---- mouse -------------------------------------------------------------

    def leaveEvent(self, event) -> None:
        self._cancel_btn.set_hover(False)
        self._finish_btn.set_hover(False)
        if not self._dragging:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        super().leaveEvent(event)

    # ---- painting --------------------------------------------------------------

    def _border_color(self) -> QColor:
        return {
            "recording": qcolor(THEME.warning),
            "done": qcolor(THEME.success),
            "error": qcolor(THEME.recording),
            "notice": qcolor(THEME.warning),
        }.get(self._state, qcolor(THEME.border_strong))

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._preview_active():
            self._paint_preview_card(p)

        pill = self._pill_rect().adjusted(1.0, 1.0, -1.0, -1.0)
        radius = pill.height() / 2.0
        path = QPainterPath()
        path.addRoundedRect(pill, radius, radius)
        p.fillPath(path, qcolor(THEME.surface))
        p.setPen(QPen(self._border_color(), 1.2))
        p.drawPath(path)

        if self._state == "recording":
            self._paint_wave(p, pill)
        elif self._state == "processing":
            self._paint_processing(p, pill)
        else:
            self._paint_status(p, pill)
        p.end()

    def _paint_wave(self, p: QPainter, pill: QRectF) -> None:
        left = pill.left() + 44
        width = pill.width() - 88
        cy = pill.center().y()
        bar_w = max(2.0, width / 24)
        gap = bar_w * 0.6
        max_h = pill.height() * 0.6
        total = 16 * bar_w + 15 * gap
        x0 = left + (width - total) / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(THEME.warning))
        for i in range(16):
            weight = 1.0 - abs(i - 7.5) * 0.045  # gentle centre emphasis
            h = max(3.0, self.display_level(i) * weight * max_h)
            rect = QRectF(x0 + i * (bar_w + gap), cy - h / 2.0, bar_w, h)
            p.drawRoundedRect(rect, bar_w / 2, bar_w / 2)

    def _paint_processing(self, p: QPainter, pill: QRectF) -> None:
        left, width = pill.left() + 28, pill.width() - 56
        bar_h = 4.0
        y = pill.center().y() - bar_h / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(THEME.border))
        p.drawRoundedRect(QRectF(left, y, width, bar_h), 2, 2)
        pulse_w = 44.0
        # Smooth ping-pong sweep at 60 FPS
        phase = self._pulse_phase / 48.0
        t = phase if phase <= 1.0 else 2.0 - phase
        eased = t * t * (3 - 2 * t)
        p.setBrush(qcolor(THEME.warning))
        p.drawRoundedRect(QRectF(left + eased * (width - pulse_w), y, pulse_w, bar_h), 2, 2)

    def _paint_status(self, p: QPainter, pill: QRectF) -> None:
        dot = {
            "done": THEME.success,
            "error": THEME.recording,
            "notice": THEME.warning,
        }.get(self._state, THEME.accent)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(dot))
        p.drawEllipse(QRectF(pill.left() + 17, pill.center().y() - 5, 10, 10))

        family = ui_font_family()
        title_font = QFont(family, 9)
        title_font.setWeight(QFont.Weight.DemiBold)
        sub_font = QFont(family, 8)
        fm_title, fm_sub = QFontMetricsF(title_font), QFontMetricsF(sub_font)
        text_left = pill.left() + 35.0
        text_width = pill.width() - 35.0 - 16.0
        if self._subtitle:
            block_h = fm_title.height() + fm_sub.height()
            top = pill.center().y() - block_h / 2.0
            title_rect = QRectF(text_left, top, text_width, fm_title.height())
            sub_rect = QRectF(text_left, top + fm_title.height(), text_width, fm_sub.height())
        else:
            title_rect, sub_rect = QRectF(text_left, pill.top(), text_width, pill.height()), QRectF()
        align = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        p.setFont(title_font)
        p.setPen(qcolor(THEME.text_primary))
        p.drawText(title_rect, align, fm_title.elidedText(self._title or "Cadence", Qt.TextElideMode.ElideRight, text_width))
        if self._subtitle:
            p.setFont(sub_font)
            p.setPen(qcolor(THEME.text_secondary))
            p.drawText(sub_rect, align, fm_sub.elidedText(self._subtitle, Qt.TextElideMode.ElideRight, text_width))

    def _paint_preview_card(self, p: QPainter) -> None:
        """Rounded transcript card; text clipped to the card and scrolled to the bottom."""
        card = self._preview_rect().adjusted(1.0, 1.0, -1.0, -1.0)
        path = QPainterPath()
        path.addRoundedRect(card, 14.0, 14.0)
        p.fillPath(path, qcolor(THEME.surface))
        p.setPen(QPen(qcolor(THEME.border_strong), 1.0))
        p.drawPath(path)

        pad = self.PREVIEW_PAD
        inner = QRectF(card.left() + pad - 1, card.top() + pad - 1, card.width() - 2 * pad + 2, card.height() - 2 * pad + 2)
        p.save()
        p.setClipRect(inner)
        p.setFont(self._preview_font())
        muted = self._preview_hint or not self._preview_text
        p.setPen(qcolor(THEME.text_muted if muted else THEME.text_primary))
        text_rect = QRectF(inner.left(), inner.top() - self._scroll, inner.width(), 100000)
        p.drawText(text_rect, int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignLeft) | int(Qt.AlignmentFlag.AlignTop),
                   self._preview_text or "Listening…")
        p.restore()
        # Soft fade at the top edge once older lines scroll out of view.
        if self._scroll > 1:
            fade = QLinearGradient(0, card.top() + 1, 0, card.top() + pad + 10)
            fade.setColorAt(0.0, qcolor(THEME.surface, 255))
            fade.setColorAt(1.0, qcolor(THEME.surface, 0))
            p.fillRect(QRectF(card.left() + 8, card.top() + 1, card.width() - 16, pad + 10), fade)


class _PillIconButton(QWidget):
    """Round icon button (✕ / ✓): 28 px hit area, semantic tint on hover, deeper on press."""

    clicked = Signal()
    SIZE = 28
    ICON = 13

    def __init__(self, icon_name: IconName, parent: QWidget, tooltip: str = "") -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._hover = False
        self._pressed = False
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip(tooltip)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def _tone(self) -> str:
        return THEME.recording if self._icon_name == IconName.CLOSE else THEME.success

    def tint_color(self) -> QColor | None:
        """Background tint for the current state (None = no fill). Always a valid colour."""
        if self._pressed:
            return qcolor(self._tone(), 64)
        if self._hover:
            return qcolor(self._tone(), 34)
        return None

    def set_hover(self, hover: bool) -> None:
        if hover != self._hover:
            self._hover = hover
            if not hover:
                self._pressed = False
            self.update()

    def is_hovered(self) -> bool:
        return self._hover

    def enterEvent(self, event) -> None:
        self.set_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.set_hover(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
            self.clicked.emit()  # fire on press: instant response in a recording pill
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        tint = self.tint_color()
        if tint is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(tint)
            p.drawEllipse(QRectF(1, 1, self.width() - 2, self.height() - 2))

        from cadence.ui.icons import _get_icon_pixmap

        # Tactile press: icon shrinks slightly (scale 0.92) instead of changing colour.
        size = self.ICON * (0.92 if self._pressed else 1.0)
        rect = QRectF((self.width() - size) / 2, (self.height() - size) / 2, size, size)
        p.drawPixmap(rect.toRect(), _get_icon_pixmap(self._icon_name, self.ICON, self._tone()))
        p.end()


class WordSuggestionCard(QWidget):
    """Bottom-right "Ask before saving" card for newly heard words.

    Non-activating like the pill: showing it or clicking its buttons never takes
    focus from the chat box. Only clicking into the text box (or Edit) lets the
    card take keyboard focus so the user can type a correction.
    """

    accepted = Signal(str, str)  # heard, word to save
    skipped = Signal(str)  # heard

    TIMEOUT_MS = 25000  # unanswered card counts as Skip

    def __init__(self, is_busy: Callable[[], bool] | None = None) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setObjectName("WordSuggestionCard")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedWidth(380)
        self._is_busy = is_busy or (lambda: False)
        self._queue: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._allow_activate = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        self._message = QLabel()
        self._message.setWordWrap(True)
        self._message.setObjectName("WordSuggestionText")
        layout.addWidget(self._message)
        self._field = QLineEdit()
        self._field.installEventFilter(self)
        self._field.returnPressed.connect(self._on_save)
        layout.addWidget(self._field)

        row = QHBoxLayout()
        row.addStretch()
        self._no_btn = self._button("No", "SecondaryButton", self._on_skip)
        self._edit_btn = self._button("Edit", "SecondaryButton", self._on_edit)
        self._yes_btn = self._button("Yes, Save", "PrimaryButton", self._on_save)
        for btn in (self._no_btn, self._edit_btn, self._yes_btn):
            row.addWidget(btn)
        layout.addLayout(row)

        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(self._on_skip)

    def _button(self, text: str, object_name: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName(object_name)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.clicked.connect(slot)
        return btn

    # ---- queue ---------------------------------------------------------
    def enqueue(self, suggestions: list[dict[str, str]]) -> None:
        known = {item["heard"].lower() for item in self._queue}
        if self._current:
            known.add(self._current["heard"].lower())
        self._queue.extend(s for s in suggestions if s.get("heard") and s["heard"].lower() not in known)
        if self._current is None:
            self._show_next()

    def current(self) -> dict[str, str] | None:
        return self._current

    def _show_next(self) -> None:
        self._timeout.stop()
        self._set_typing(False)
        if not self._queue:
            self._current = None
            self.hide()
            return
        if self._is_busy():  # never pop up mid-dictation
            QTimer.singleShot(1500, self._show_next)
            return
        self._current = self._queue.pop(0)
        if self._current.get("kind") == "uncertain":
            self._present_question(f"Didn't recognize '{self._current['heard']}' — What is this word?",
                                   self._current.get("guess", ""))
        else:
            self._message.setText(
                f"New word: '{self._current['heard']}' — Is this correct? Save to dictionary?"
            )
            self._field.hide()
            self._yes_btn.setText("Yes, Save")
            self._no_btn.setText("No")
            self._edit_btn.show()
        self.adjustSize()
        self._position_bottom_right()
        self.show()
        self.raise_()
        _set_noactivate(self, True)
        self._timeout.start(self.TIMEOUT_MS)

    def _present_question(self, message: str, prefill: str) -> None:
        self._message.setText(message)
        self._field.setText(prefill)
        self._field.setPlaceholderText("Type the correct word")
        self._field.show()
        self._field.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._yes_btn.setText("Save")
        self._no_btn.setText("Skip")
        self._edit_btn.hide()

    # ---- actions -------------------------------------------------------
    def _on_save(self) -> None:
        """Save: the typed word, else the pre-filled suggestion. Never fails on an empty box."""
        if self._current is None:
            return
        heard = self._current["heard"]
        typed = "" if self._field.isHidden() else " ".join(self._field.text().split())
        word = typed or " ".join(self._current.get("guess", "").split()) or heard
        self._current = None
        self.accepted.emit(heard, word)
        self._show_next()

    def _on_skip(self) -> None:
        if self._current is None:
            return
        heard = self._current["heard"]
        self._current = None
        self.skipped.emit(heard)
        self._show_next()

    def _on_edit(self) -> None:
        if self._current is None:
            return
        self._present_question(
            f"Edit '{self._current['heard']}' before saving:",
            self._current.get("guess") or self._current["heard"],
        )
        self.adjustSize()
        self._position_bottom_right()
        self._set_typing(True)

    # ---- focus handling ------------------------------------------------
    def _set_typing(self, enabled: bool) -> None:
        """Allow activation only while the user is typing a correction."""
        self._allow_activate = enabled
        if enabled:
            self._timeout.stop()
            _set_noactivate(self, False)
            self.activateWindow()
            self._field.setFocus()
            self._field.selectAll()

    def eventFilter(self, obj, event) -> bool:
        if obj is self._field and event.type() == QEvent.Type.MouseButtonPress and not self._allow_activate:
            self._set_typing(True)
        return super().eventFilter(obj, event)

    def nativeEvent(self, event_type, message):
        if not self._allow_activate:
            reply = mouse_activate_reply(_native_msg_id(event_type, message) or 0)
            if reply is not None:
                return True, reply
        return super().nativeEvent(event_type, message)

    def _position_bottom_right(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            return
        geo = screen.availableGeometry()
        self.move(geo.right() - self.width() - 24, geo.bottom() - self.height() - 24)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 14.0, 14.0)
        p.fillPath(path, QColor(THEME.surface))
        p.setPen(QPen(QColor(THEME.border_strong), 1.2))
        p.drawPath(path)
        p.end()


def _set_noactivate(widget: QWidget, enabled: bool) -> None:
    """Toggle WS_EX_NOACTIVATE on a top-level window (no-op off Windows)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = int(widget.winId())
        GWL_EXSTYLE = -20
        style = ctypes.windll.user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        style = style | WS_EX_NOACTIVATE if enabled else style & ~WS_EX_NOACTIVATE
        ctypes.windll.user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)
    except Exception as exc:
        _LOG.warning("WS_EX_NOACTIVATE toggle failed: %s", exc)
