"""Round-6 fixes ONLY: scrollbar track sub-controls, Home overlap at small sizes,
pill position selector buttons + child-transparent real mouse dragging."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QWidget

_app = QApplication.instance() or QApplication([])

from cadence.config import ThemeMode
from cadence.core.database import Database
from cadence.ui.main_window import MainWindow, SettingsDialog
from cadence.ui.pill import FloatingPill
from cadence.ui.theme import build_stylesheet


def _window(tmp: str) -> MainWindow:
    return MainWindow(
        Database(Path(tmp) / "test.db"),
        on_retry=lambda entry_id: None,
        on_history_changed=lambda: None,
        on_dictionary_changed=lambda: None,
        on_open_window=lambda: None,
    )


def _pump() -> None:
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


def _block(qss: str, selector: str) -> str:
    return qss.split(selector, 1)[1].split("}", 1)[0]


class TestScrollbarTrackQSS(unittest.TestCase):
    def test_no_checkerboard_subcontrols_both_themes(self) -> None:
        for mode, handle, hover in (
            (ThemeMode.WARM_CREAM, "#C2B9AE", "#8F8579"),
            (ThemeMode.WARM_ESPRESSO, "#5A524B", "#7A7067"),
        ):
            qss = build_stylesheet(mode)
            self.assertIn("background: none;", _block(qss, "QScrollBar::add-page:vertical"))
            self.assertIn("background: none;", _block(qss, "QScrollBar::sub-page:vertical"))
            self.assertIn("background: none;", _block(qss, "QScrollBar::add-page:horizontal"))
            for sel in ("QScrollBar::add-line:vertical", "QScrollBar::up-arrow:vertical", "QScrollBar::down-arrow:vertical"):
                block = _block(qss, sel)
                self.assertIn("0px", block, sel)
            bar = _block(qss, "QScrollBar:vertical {")
            self.assertIn("background: transparent", bar)
            self.assertIn("width: 6px", bar)
            self.assertIn("margin: 4px 2px 4px 0px", bar)
            self.assertIn("border: none", bar)
            thumb = _block(qss, "QScrollBar::handle:vertical {")
            self.assertIn(handle, thumb)
            self.assertIn("border-radius: 3px", thumb)
            self.assertIn("min-height: 44px", thumb)
            self.assertIn(hover, _block(qss, "QScrollBar::handle:vertical:hover {"))


class TestHomeNoOverlap(unittest.TestCase):
    def _assert_no_overlap(self, window: MainWindow, width_spec: str) -> None:
        page = window._home_page
        rail = window._home_stats_column
        self.assertEqual(rail.width(), 230, width_spec)
        self.assertEqual(window._home_left_column.minimumWidth(), 380)
        # Map every rect into page coordinates before comparing (geometry() is parent-local)
        def right_in_page(widget) -> int:
            return widget.mapTo(page, window._home_page.rect().topLeft()).x() + widget.width()

        def left_in_page(widget) -> int:
            return widget.mapTo(page, window._home_page.rect().topLeft()).x()

        rail_left = left_in_page(rail)
        self.assertLessEqual(right_in_page(window._search_input), rail_left, width_spec)
        self.assertLessEqual(right_in_page(window._feed_card), rail_left, width_spec)
        self.assertLessEqual(right_in_page(window._home_left_column), rail_left, width_spec)
        self.assertLessEqual(right_in_page(window._feed_area), rail_left, width_spec)
        self.assertGreaterEqual(window._home_left_column.width(), 380, width_spec)

    def test_no_overlap_1020x700_and_1920x1080(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            self.assertEqual(window.minimumSize().width(), 1020)
            self.assertEqual(window.minimumSize().height(), 680)
            window.db.create_transcription("a.wav", 1000, clean_text="hello world feed row", status="completed")
            window.refresh_history()
            for w, h in ((1020, 700), (1920, 1080)):
                window.resize(w, h)
                window.show()
                _pump()
                window._switch_page(0)
                _pump()
                self._assert_no_overlap(window, f"{w}x{h}")
            window.close()


class _EdgeController:
    """Fake controller wired to a real pill, mirroring __main__'s on_pill_edge."""

    def __init__(self, pill: FloatingPill, db: Database) -> None:
        self._pill = pill
        self._db = db
        self.moves: list[str] = []

    def move_pill_to_edge(self, edge: str) -> None:
        self.moves.append(edge)
        self._pill.move_to_edge(edge)

    def reset_pill_position(self) -> None:
        self._pill.reset_position()

    def load_pill_edge(self) -> str:
        raw = self._db.get_setting("pill_position", "").strip().lower()
        return raw if raw in ("bottom", "top", "left", "right") else "bottom"


class TestPillPositionButtons(unittest.TestCase):
    def test_four_buttons_move_pill_and_persist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            pill = FloatingPill()
            pill.set_pill_mode("live_preview")
            pill.set_state("recording", "Listening", "")
            pill.set_preview_text("preview words here")
            pill.show()
            _pump()
            window._controller = _EdgeController(pill, window.db)
            dialog = SettingsDialog(window.db, window)
            # dialog captured controller at open time from the parent
            dialog._controller = window._controller
            geo = QApplication.primaryScreen().availableGeometry()
            self.assertEqual([b.text() for b in dialog._pill_position_buttons.values()], ["Bottom", "Top", "Left", "Right"])
            for edge in ("top", "left", "right", "bottom"):
                dialog._pill_position_buttons[edge].click()
                _pump()
                self.assertEqual(window.db.get_setting("pill_position"), edge, edge)
                self.assertEqual(pill._docked_edge, edge, edge)
                self.assertEqual(pill.pos(), pill._edge_center_pos(edge, geo), edge)
                self.assertEqual(window._toast_label.text(), f"Pill moved to {edge.capitalize()}")
                self.assertEqual(dialog._pill_position_buttons[edge].property("active"), "true")
                if edge == "top":
                    self.assertGreater(pill._preview_rect().top(), pill._pill_rect().bottom() - pill._pill_rect().height())
            dialog.close(); pill.hide(); pill.deleteLater(); window.close()


def _mouse(type_, local: QPointF, global_: QPointF, buttons=Qt.MouseButton.NoButton, button=Qt.MouseButton.NoButton):
    return QMouseEvent(type_, local, global_, button, buttons, Qt.KeyboardModifier.NoModifier)


class TestPillRealMouseDrag(unittest.TestCase):
    def test_center_pixel_not_blocked_by_children_and_drag_reaches_pill(self) -> None:
        pill = FloatingPill()
        pill.set_pill_mode("live_preview")
        pill.set_state("recording", "Listening", "")
        pill.set_preview_text("some preview words")
        pill.show()
        _pump()
        try:
            centre = pill._pill_rect().center()
            # No child widget intercepts the centre waveform point (childAt returns
            # None/the pill itself there, or only a mouse-transparent child):
            hit = pill.childAt(centre.toPoint())
            self.assertTrue(
                hit is None
                or hit is pill
                or hit.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents),
                f"child {hit!r} blocks the drag handle",
            )
            for child in pill.findChildren(QWidget):
                if child not in (pill._cancel_btn, pill._finish_btn):
                    self.assertTrue(child.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
            self.assertFalse(pill._cancel_btn.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
            self.assertFalse(pill._finish_btn.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))

            start_pos = pill.pos()
            global_press = QPointF(start_pos) + centre
            # Deliver through Qt's event system at real pixel coordinates, like Windows would
            sent = QApplication.sendEvent(
                pill,
                _mouse(QEvent.Type.MouseButtonPress, centre, global_press, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton),
            )
            self.assertTrue(sent)
            self.assertIsNotNone(pill._drag_from)
            delta = QPoint(120, -80)
            global_move = global_press + QPointF(delta)
            QApplication.sendEvent(
                pill,
                _mouse(QEvent.Type.MouseMove, centre + QPointF(delta), global_move, Qt.MouseButton.LeftButton),
            )
            _pump()
            self.assertTrue(pill._dragging)
            self.assertNotEqual(pill.pos(), start_pos)
            QApplication.sendEvent(
                pill,
                _mouse(QEvent.Type.MouseButtonRelease, centre + QPointF(delta), global_move, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton),
            )
            _pump()
            self.assertFalse(pill._dragging)
            self.assertIsNotNone(pill.saved_offset())
        finally:
            pill.hide(); pill.deleteLater(); _pump()


if __name__ == "__main__":
    unittest.main()
