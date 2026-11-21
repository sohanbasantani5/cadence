"""Frameless, always-on-top floating recording capsule with live waveform meter and interactive controls."""

from __future__ import annotations

import logging
import sys
from typing import Callable

from PySide6.QtCore import (
    Qt,
    QTimer,
    QRectF,
    QPropertyAnimation,
    QEasingCurve,
    QPoint,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QCursor,
    QMouseEvent,
)
from PySide6.QtWidgets import QApplication, QWidget

from cadence.config import THEME, ui_font_family
from cadence.ui.icons import IconName, IconWidget


_LOG = logging.getLogger("cadence.pill")

# Windows extended window style: WS_EX_NOACTIVATE = 0x08000000
# Prevents the window from stealing focus when shown/activated
WS_EX_NOACTIVATE = 0x08000000


class FloatingPill(QWidget):
    """
    Compact matte espresso capsule with interactive controls:
    - Left: ✕ (cancel) — saves audio to Recent for 3-dot Retry
    - Center: 16-bar Dynamic Wave (60 FPS, warm gold) or Static Flat bar
    - Right: ✓ (stop/finish) — in Toggle mode, stops & transcribes immediately
    - 140ms fade-in/out, WS_EX_NOACTIVATE preserved
    """

    cancel_clicked = Signal()
    finish_clicked = Signal()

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

        # Default: Dynamic Wave recording mode (248×42)
        self._recording_width = 248
        self._recording_height = 42
        self._status_width = 260
        self._status_height = 44
        self.setFixedSize(self._recording_width, self._recording_height)

        # Apply WS_EX_NOACTIVATE on Windows to prevent focus stealing
        if sys.platform == "win32":
            try:
                import ctypes
                hwnd = int(self.winId())
                GWL_EXSTYLE = -20
                exstyle = ctypes.windll.user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
                ctypes.windll.user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_NOACTIVATE)
            except Exception:
                pass

        self._state = "hidden"  # hidden | recording | processing | done | notice | error
        self._title = ""
        self._subtitle = ""
        self._levels: list[float] = [0.08] * 16
        self._smoothed_levels: list[float] = [0.08] * 16
        self._pulse_phase = 0
        self._pill_mode = "dynamic"  # "dynamic" or "static"

        # Smooth fade animation (140ms in/out)
        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(140)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_direction = "in"  # "in" or "out"
        self._fade_anim.finished.connect(self._on_fade_finished)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide_pill)

        # 60 FPS animation timer for dynamic wave
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)  # ~60 FPS
        self._anim_timer.timeout.connect(self._tick_animation)

        # Interactive control buttons
        self._cancel_btn = _PillIconButton(IconName.CLOSE, self, tooltip="Cancel (saves audio)")
        self._cancel_btn.clicked.connect(self.cancel_clicked.emit)
        self._cancel_btn.hide()

        self._finish_btn = _PillIconButton(IconName.CHECK, self, tooltip="Finish & Transcribe")
        self._finish_btn.clicked.connect(self.finish_clicked.emit)
        self._finish_btn.hide()

        self._hover_left = False
        self._hover_right = False
        self.setMouseTracking(True)

    def set_pill_mode(self, mode: str) -> None:
        """Switch between 'dynamic' and 'static' pill modes."""
        self._pill_mode = mode
        self.update()

    def position_bottom_center(self) -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 24  # 24px above taskbar
        self.move(x, y)

    def set_state(self, state: str, title: str = "", subtitle: str = "") -> None:
        """Update the pill and guarantee it becomes visible for any non-hidden state.

        Stops any in-flight fade, re-centers, raises, and fades 0.0 -> 1.0.
        Never leaves the pill stuck at opacity 0.0. ``WS_EX_NOACTIVATE`` is kept.
        """
        _LOG.info("pill.set_state(state=%r, title=%r, subtitle=%r)", state, title, subtitle)
        self._hide_timer.stop()
        self._stop_fade()
        self._state = state
        self._title = title
        self._subtitle = subtitle

        if state == "hidden":
            self._anim_timer.stop()
            self._cancel_btn.hide()
            self._finish_btn.hide()
            self._fade_out_and_hide()
            return

        # Size based on state
        if state == "recording":
            self.setFixedSize(self._recording_width, self._recording_height)
            self._anim_timer.start()
            self._cancel_btn.show()
            self._finish_btn.show()  # Toggle mode: finish immediately
        elif state == "processing":
            self.setFixedSize(self._status_width, self._status_height)
            self._anim_timer.start()
            self._cancel_btn.hide()
            self._finish_btn.hide()
        else:  # done, notice, error
            self.setFixedSize(self._status_width, self._status_height)
            self._anim_timer.stop()
            self._cancel_btn.hide()
            self._finish_btn.hide()
            auto_hide_ms = 2400 if state == "done" else 3400
            self._hide_timer.start(auto_hide_ms)

        self.position_bottom_center()

        # Show + raise first, then fade in 0.0 -> 1.0
        self.setWindowOpacity(0.0)
        self.show()
        self.raise_()
        self._apply_noactivate()

        self._fade_direction = "in"
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.start()
        # Safety net: if the animation is interrupted, force full opacity.
        QTimer.singleShot(220, self._ensure_visible)
        self.update()

    def set_pill_state(self, state: str, title: str = "", subtitle: str = "") -> None:
        """Alias used by the bridge/controller (kept for API compatibility)."""
        self.set_state(state, title, subtitle)

    def _ensure_visible(self) -> None:
        if self._state != "hidden" and self.isVisible() and self.windowOpacity() < 1.0:
            self.setWindowOpacity(1.0)
            self.update()

    def _apply_noactivate(self) -> None:
        """Re-apply WS_EX_NOACTIVATE after the native window exists/is shown."""
        if sys.platform != "win32":
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            exstyle = ctypes.windll.user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_NOACTIVATE)
            _LOG.info("pill WS_EX_NOACTIVATE applied (hwnd=%s)", hwnd)
        except Exception as exc:
            _LOG.warning("pill WS_EX_NOACTIVATE could not be applied: %s", exc)

    def _stop_fade(self) -> None:
        self._fade_anim.stop()

    def set_levels(self, levels: list[float]) -> None:
        """Update raw audio levels and apply exponential smoothing for 60 FPS fluidity."""
        if len(levels) >= 16:
            # Exponential smoothing: new = old * 0.7 + current * 0.3
            for i in range(16):
                self._smoothed_levels[i] = self._smoothed_levels[i] * 0.7 + levels[i] * 0.3
        self.update()

    def hide_pill(self) -> None:
        """Auto-hide path — routes through set_state so the transition is logged."""
        self.set_state("hidden", "", "")

    def _fade_out_and_hide(self) -> None:
        """Fade out 1.0 -> 0.0 then hide."""
        self._stop_fade()
        self._fade_direction = "out"
        self._fade_anim.setStartValue(self.windowOpacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        """Single finished handler — dispatches on fade direction (no reconnects)."""
        if self._fade_direction == "out":
            if self._state == "hidden":
                self.hide()
        else:
            if self._state != "hidden":
                self.setWindowOpacity(1.0)
                self.update()

    def _tick_animation(self) -> None:
        self._pulse_phase = (self._pulse_phase + 1) % 16
        self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_left = False
        self._hover_right = False
        self._cancel_btn.set_hover(False)
        self._finish_btn.set_hover(False)
        super().leaveEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        # Detect hover over left/right control zones
        left_zone = self.width() * 0.2
        right_zone = self.width() * 0.8

        if event.position().x() < left_zone:
            self._hover_left = True
            self._cancel_btn.set_hover(True)
        else:
            self._hover_left = False
            self._cancel_btn.set_hover(False)

        if event.position().x() > right_zone:
            self._hover_right = True
            self._finish_btn.set_hover(True)
        else:
            self._hover_right = False
            self._finish_btn.set_hover(False)

        self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        radius = rect.height() / 2.0
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        # Matte espresso surface
        p.fillPath(path, QColor(THEME.surface))

        # Border color by state
        border_color = QColor(THEME.border_strong)
        if self._state == "recording":
            border_color = QColor(THEME.warning)  # Warm gold for recording
        elif self._state == "done":
            border_color = QColor(THEME.success)
        elif self._state == "error":
            border_color = QColor(THEME.recording)
        elif self._state == "notice":
            border_color = QColor(THEME.warning)

        p.setPen(QPen(border_color, 1.2))
        p.drawPath(path)

        # Left: Cancel button (✕) — shown on hover or when recording
        if self._state == "recording":
            cancel_x = 10
            cancel_y = (self.height() - 22) // 2
            self._cancel_btn.move(cancel_x, cancel_y)
            self._cancel_btn.setFixedSize(22, 22)
            self._cancel_btn.update()

            # Draw hover background for cancel
            if self._hover_left or self._cancel_btn.is_hovered():
                hover_rect = QRectF(cancel_x - 4, cancel_y - 4, 30, 30)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(THEME.recording_subtle))
                p.drawEllipse(hover_rect)

        # Right: Finish button (✓) — shown on hover or when recording
        if self._state == "recording":
            finish_x = self.width() - 32
            finish_y = (self.height() - 22) // 2
            self._finish_btn.move(finish_x, finish_y)
            self._finish_btn.setFixedSize(22, 22)
            self._finish_btn.update()

            if self._hover_right or self._finish_btn.is_hovered():
                hover_rect = QRectF(finish_x - 4, finish_y - 4, 30, 30)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(THEME.accent_subtle))
                p.drawEllipse(hover_rect)

        # Center content area
        if self._state == "recording":
            center_start = 44
            center_end = self.width() - 44
            center_width = center_end - center_start
            center_x = center_start
            center_y = self.height() / 2.0

            if self._pill_mode == "dynamic":
                # 16 silky smooth center-weighted bars at 60 FPS — warm gold (#B98A3C)
                bar_w = max(2.0, center_width / 22)
                gap = bar_w * 0.5
                max_h = self.height() * 0.55

                for i in range(16):
                    amp = self._smoothed_levels[i] if i < len(self._smoothed_levels) else 0.08
                    # Center-weighted: bars 7-8 are tallest
                    center_weight = 1.0 - abs(i - 7.5) * 0.07
                    amp *= center_weight
                    h = max(3.0, amp * max_h)

                    x = center_start + (center_width - 16 * (bar_w + gap)) / 2 + i * (bar_w + gap)
                    y = center_y - h / 2.0

                    bar_rect = QRectF(x, y, bar_w, h)
                    bar_path = QPainterPath()
                    bar_path.addRoundedRect(bar_rect, bar_w / 2, bar_w / 2)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(THEME.warning))  # Warm gold waveform
                    p.drawPath(bar_path)

            else:  # static flat mode
                # Single flat horizontal bar with subtle pulse
                bar_h = 4
                bar_y = center_y - bar_h / 2
                bar_rect = QRectF(center_start + 10, bar_y, center_width - 20, bar_h)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(THEME.border))
                p.drawRoundedRect(bar_rect, 2, 2)

                # Pulse indicator
                pulse_w = 20
                pulse_x = center_start + (self._pulse_phase % 10) * (center_width - 20 - pulse_w) / 9
                pulse_rect = QRectF(pulse_x, bar_y, pulse_w, bar_h)
                p.setBrush(QColor(THEME.warning))  # Warm gold pulse
                p.drawRoundedRect(pulse_rect, 2, 2)

        elif self._state == "processing":
            # Scanning pulse animation — warm gold
            center_start = 30
            center_end = self.width() - 30
            center_width = center_end - center_start
            bar_h = 4
            bar_y = self.height() / 2.0 - bar_h / 2

            # Background track
            track_rect = QRectF(center_start, bar_y, center_width, bar_h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(THEME.border))
            p.drawRoundedRect(track_rect, 2, 2)

            # Moving pulse — warm gold
            pulse_w = 40
            pulse_x = center_start + (self._pulse_phase % 16) * (center_width - pulse_w) / 15
            pulse_rect = QRectF(pulse_x, bar_y, pulse_w, bar_h)
            p.setBrush(QColor(THEME.warning))  # Warm gold pulse
            p.drawRoundedRect(pulse_rect, 2, 2)

        else:
            # Status states (done, notice, error) — dot + title/subtitle, all
            # vertically centred with AlignVCenter so nothing hugs the border.
            dot_rect = QRectF(18, (self.height() - 10) / 2.0, 10, 10)
            p.setPen(Qt.PenStyle.NoPen)
            if self._state == "done":
                p.setBrush(QColor(THEME.success))
            elif self._state == "error":
                p.setBrush(QColor(THEME.recording))
            elif self._state == "notice":
                p.setBrush(QColor(THEME.warning))
            else:
                p.setBrush(QColor(THEME.accent))
            p.drawEllipse(dot_rect)

            family = ui_font_family()
            title_font = QFont(family, 9)
            title_font.setWeight(QFont.Weight.DemiBold)
            sub_font = QFont(family, 8)
            fm_title = QFontMetricsF(title_font)
            fm_sub = QFontMetricsF(sub_font)
            text_left = 36.0
            text_width = self.width() - text_left - 16.0
            title_rect = QRectF(text_left, 1.0, text_width, self.height() - 2.0)

            if self._subtitle:
                block_h = fm_title.height() + fm_sub.height()
                block_y = (self.height() - block_h) / 2.0
                title_rect = QRectF(text_left, block_y, text_width, fm_title.height())
                sub_rect = QRectF(text_left, block_y + fm_title.height(), text_width, fm_sub.height())
            else:
                sub_rect = QRectF()

            p.setFont(title_font)
            p.setPen(QColor(THEME.text_primary))
            p.drawText(title_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._title or "Cadence")

            if self._subtitle:
                p.setFont(sub_font)
                p.setPen(QColor(THEME.text_secondary))
                p.drawText(sub_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._subtitle)

        p.end()


class _PillIconButton(QWidget):
    """Tiny icon button for pill controls (✕, ✓)."""

    clicked = Signal()

    def __init__(self, icon_name: IconName, parent: QWidget, tooltip: str = "") -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._hover = False
        self.setFixedSize(22, 22)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip(tooltip)

    def set_hover(self, hover: bool) -> None:
        self._hover = hover
        self.update()

    def is_hovered(self) -> bool:
        return self._hover

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0, 0, self.width(), self.height())

        # Background on hover
        if self._hover:
            p.setPen(Qt.PenStyle.NoPen)
            if self._icon_name == IconName.CLOSE:
                p.setBrush(QColor(THEME.recording_subtle))
            else:
                p.setBrush(QColor(THEME.accent_subtle))
            p.drawEllipse(rect.adjusted(1, 1, -1, -1))

        # Draw icon
        icon_size = 12
        icon_rect = QRectF(
            (self.width() - icon_size) / 2,
            (self.height() - icon_size) / 2,
            icon_size,
            icon_size,
        )

        color = THEME.recording if self._icon_name == IconName.CLOSE else THEME.success
        if self._hover:
            color = THEME.text_primary

        # Render icon using cached high-DPI SVG pixmap
        icon_size = 12
        icon_rect = QRectF(
            (self.width() - icon_size) / 2,
            (self.height() - icon_size) / 2,
            icon_size,
            icon_size,
        )

        color_str = THEME.recording if self._icon_name == IconName.CLOSE else THEME.success
        if self._hover:
            color_str = THEME.text_primary

        from cadence.ui.icons import _get_icon_pixmap

        pixmap = _get_icon_pixmap(self._icon_name, icon_size, color_str)
        p.drawPixmap(icon_rect.toRect(), pixmap)