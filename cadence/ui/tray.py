"""Minimal vector-drawn system tray icon and menu for Cadence."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from cadence.config import THEME
from cadence.ui.icons import cadence_app_icon


def create_cadence_icon() -> QIcon:
    """Return the approved mascot icon, falling back to the vector glyph."""
    icon = cadence_app_icon()
    if not icon.isNull():
        return icon
    return _render_vector_icon()


def _render_vector_icon() -> QIcon:
    """Render a crisp 64x64 minimal obsidian + warm-brass waveform glyph."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(THEME.surface))
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)

    bars = [16, 30, 40, 24, 14]
    bar_w = 5
    gap = 4
    total_w = len(bars) * bar_w + (len(bars) - 1) * gap
    start_x = (64 - total_w) // 2
    p.setBrush(QColor(THEME.accent))
    for i, h in enumerate(bars):
        x = start_x + i * (bar_w + gap)
        y = (64 - h) // 2
        p.drawRoundedRect(x, y, bar_w, h, 2.5, 2.5)
    p.end()
    return QIcon(pm)


class CadenceTray(QSystemTrayIcon):
    def __init__(
        self,
        *,
        on_open: Callable[[], None],
        on_toggle_record: Callable[[], None],
        on_copy_last: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        super().__init__(create_cadence_icon())
        self.setToolTip("Cadence — Voice Dictation")

        menu = QMenu()
        menu.addAction("Open Cadence").triggered.connect(on_open)
        menu.addAction("Start / Stop Dictation").triggered.connect(on_toggle_record)
        menu.addAction("Copy Last Transcription").triggered.connect(on_copy_last)
        menu.addSeparator()
        menu.addAction("Quit Cadence").triggered.connect(on_quit)
        self.setContextMenu(menu)

        self.activated.connect(
            lambda reason: on_open()
            if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick)
            else None
        )
