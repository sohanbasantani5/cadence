"""Round-5 fixes: dynamic-margin layout widths, models single-row, live stats/greeting,
search highlight+count, 4-edge draggable pill during recording."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

_app = QApplication.instance() or QApplication([])

from cadence.config import ThemeMode, set_theme_mode
from cadence.core.database import Database
from cadence.core.models import MODEL_REGISTRY
from cadence.ui.main_window import MainWindow, _dynamic_side_margin
from cadence.ui.pill import FloatingPill
from cadence.ui.widgets import DictionaryRow, HomeFeedCard, highlight_matches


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


class TestDynamicLayoutWidths(unittest.TestCase):
    def test_side_margin_formula(self) -> None:
        self.assertEqual(_dynamic_side_margin(1920, 1120), 400)
        self.assertEqual(_dynamic_side_margin(1000, 1120), 36)  # never below 36, never negative
        self.assertEqual(_dynamic_side_margin(1660, 960), 350)

    def test_1920_home_feed_and_models_card_widths_no_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.resize(1920, 1080)
            window.show()
            _pump()
            window._switch_page(0)
            _pump()
            feed_w = window._home_left_column.width()
            self.assertGreaterEqual(feed_w, 720, f"home feed squeezed to {feed_w}px")
            self.assertEqual(window._home_stats_column.width(), 230)
            margins = window._home_layout.contentsMargins()
            self.assertEqual(margins.left(), margins.right())
            self.assertGreater(margins.left(), 36)  # wide screen: generous symmetric whitespace

            window._switch_page(3)  # Models (Home, Meetings, Dictionary precede it)
            _pump()
            cards = [w for w in window.findChildren(type(window._page_models)) if w.objectName() == "ModelCard"]
            self.assertTrue(cards)
            card = cards[0]
            self.assertGreaterEqual(card.width(), 850, f"model card only {card.width()}px")
            for child in card.findChildren(QPushButton) + card.findChildren(QLabel):
                if child.isVisible() or True:
                    self.assertLessEqual(child.geometry().right(), card.width(), child.text())
                    self.assertGreaterEqual(child.geometry().left(), 0, child.text())
            window.close()

    def test_models_single_status_group_no_duplicate_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window._refresh_models()
            cards = [w for w in window.findChildren(type(window._page_models)) if w.objectName() == "ModelCard"]
            self.assertEqual(len(cards), len(MODEL_REGISTRY))
            active_cards = []
            for card in cards:
                labels = [lbl.text() for lbl in card.findChildren(QLabel)]
                # No far-right green status label duplicating the action
                self.assertNotIn("Active", labels)
                self.assertNotIn("Not downloaded", labels)
                self.assertNotIn("Downloaded", labels)
                buttons = [b.text() for b in card.findChildren(QPushButton)]
                if "Active" in buttons:
                    active_cards.append((card, buttons))
                    self.assertEqual(buttons.count("Active"), 1)
                    self.assertIn("Delete", buttons)
                elif "Use" in buttons:
                    self.assertIn("Delete", buttons)
                else:
                    self.assertIn("Download", buttons)
            self.assertEqual(len(active_cards), 1)  # exactly one active model card
            window.close()


class TestLiveStatsAndGreeting(unittest.TestCase):
    def test_completed_and_raw_only_count_cancelled_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            db.create_transcription("a.wav", 60000, clean_text="one two three four five", status="raw_only")
            db.create_transcription("b.wav", 60000, clean_text="six seven eight", status="completed")
            db.create_transcription("c.wav", 60000, clean_text="ignored words here now", status="cancelled")
            stats = db.recalculate_lifetime_stats()
            self.assertEqual(stats.total_words, 8)
            self.assertGreater(stats.avg_wpm, 0)
            self.assertGreaterEqual(stats.day_streak, 1)

    def test_home_cards_update_live_after_dictation_and_greeting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            set_theme_mode(ThemeMode.WARM_CREAM)
            window = _window(tmp)
            window.db.set_setting("user_name", "Sohan")
            # Simulate a completed dictation: entry lands + stats increment (controller path)
            window.db.create_transcription("a.wav", 30000, clean_text="hello brave new world again", status="raw_only")
            window.db.update_lifetime_stats_on_dictation(5, 30000)
            window.refresh_history()  # bridge.history_changed path
            _pump()
            self.assertEqual(window._stat_cards["total words"].value_text(), "5")
            self.assertGreater(int(window._stat_cards["wpm"].value_text()), 0)
            self.assertGreaterEqual(int(window._stat_cards["day streak"].value_text()), 1)
            self.assertEqual(window._greeting.text(), "Welcome back, Sohan")
            window.close()


class TestSearchHighlightAndCount(unittest.TestCase):
    def setUp(self) -> None:
        set_theme_mode(ThemeMode.WARM_CREAM)

    def test_highlight_helper_escapes_and_counts(self) -> None:
        html, count = highlight_matches("Worse and worse <b>worse</b>", "worse")
        self.assertEqual(count, 3)
        self.assertEqual(html.count("<span"), 3)
        self.assertIn("&lt;b&gt;", html)
        self.assertNotIn("<b>worse</b>", html)
        self.assertIn("#FDE68A", html)
        empty, zero = highlight_matches("anything <x>", "")
        self.assertEqual(zero, 0)
        self.assertEqual(empty, "anything &lt;x&gt;")

    def test_home_search_highlights_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.set_setting("user_name", "Sohan")
            window.db.create_transcription("a.wav", 1000, clean_text="this is worse than worse <worse>", status="completed")
            window.db.create_transcription("b.wav", 1000, clean_text="totally fine text", status="completed")
            window.show(); _pump()
            window._search_input.setText("worse")
            _pump()
            self.assertEqual(window._search_count_lbl.text(), "3 matches")
            cards = window.findChildren(HomeFeedCard)
            self.assertEqual(len(cards), 1)
            body_html = cards[0]._body.text()
            self.assertIn(">worse</span>", body_html.lower())
            self.assertIn("&lt;", body_html)  # angle brackets escaped, never raw tags
            self.assertIn("&gt;", body_html)
            self.assertNotIn("<worse>", body_html)
            window._search_input.clear()
            _pump()
            self.assertEqual(window._search_count_lbl.text(), "")
            window.close()

    def test_home_search_single_match_wording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.create_transcription("a.wav", 1000, clean_text="one worse day", status="completed")
            window.show(); _pump()
            window._search_input.setText("worse")
            _pump()
            self.assertEqual(window._search_count_lbl.text(), "1 match")
            window.close()

    def test_dictionary_search_highlights_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("worse worseword")
            window.db.add_dictionary_word("serene")
            window.show(); _pump()
            window._dict_search.setText("worse")
            _pump()
            self.assertEqual(window._dict_search_count_lbl.text(), "2 matches")
            rows = [r for r in window.findChildren(DictionaryRow) if "worse" in r.word.word]
            self.assertEqual(len(rows), 1)
            self.assertIn("<span", rows[0]._word_lbl.text())
            window._dict_search.clear()
            _pump()
            self.assertEqual(window._dict_search_count_lbl.text(), "")
            window.close()


def _mouse(type_, local: QPointF, global_: QPointF, buttons=Qt.MouseButton.NoButton, button=Qt.MouseButton.NoButton):
    return QMouseEvent(type_, local, global_, button, buttons, Qt.KeyboardModifier.NoModifier)


class TestPillDragAndSnap(unittest.TestCase):
    def setUp(self) -> None:
        self.pill = FloatingPill()
        self.pill.set_pill_mode("live_preview")
        self.pill.set_state("recording", "Listening", "")
        self.pill.set_preview_text("hello world preview text")
        self.pill.show()
        _pump()

    def tearDown(self) -> None:
        self.pill.hide()
        self.pill.deleteLater()
        _pump()

    def test_hover_cursor_openhand_middle_only(self) -> None:
        pill_rect = self.pill._pill_rect()
        centre = pill_rect.center()
        self.pill.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, centre, QPointF(self.pill.pos()) + centre))
        self.assertEqual(self.pill.cursor().shape(), Qt.CursorShape.OpenHandCursor)
        # Over the cancel button zone: not the drag cursor on the pill itself
        left_edge = QPointF(pill_rect.left() + 14, centre.y())
        self.pill.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, left_edge, QPointF(self.pill.pos()) + left_edge))
        self.assertNotEqual(self.pill.cursor().shape(), Qt.CursorShape.OpenHandCursor)

    def test_snap_all_four_edges_and_free_drop(self) -> None:
        geo = QRect(0, 0, 1920, 1080)
        p = self.pill
        w, h = p.width(), p.height()
        cx = 1920 // 2 - w // 2  # x that centers the pill horizontally
        # Bottom-center default
        pos, edge = p.snap_to_edges(QPoint(cx, 1000), geo)
        self.assertEqual(edge, "bottom")
        self.assertEqual(pos, p._edge_center_pos("bottom", geo))
        # Top-center
        pos, edge = p.snap_to_edges(QPoint(cx, 10), geo)
        self.assertEqual(edge, "top")
        self.assertEqual(pos, p._edge_center_pos("top", geo))
        # Left-center
        pos, edge = p.snap_to_edges(QPoint(5, 500), geo)
        self.assertEqual(edge, "left")
        self.assertEqual(pos, p._edge_center_pos("left", geo))
        # Right-center
        pos, edge = p.snap_to_edges(QPoint(1920 - w - 5, 500), geo)
        self.assertEqual(edge, "right")
        self.assertEqual(pos, p._edge_center_pos("right", geo))
        # Free drop far from centers: exact position kept (clamped)
        pos, edge = p.snap_to_edges(QPoint(400, 300), geo)
        self.assertIsNone(edge)
        self.assertEqual((pos.x(), pos.y()), (400, 300))

    def test_drag_while_recording_moves_snaps_top_preview_flips_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            emitted: list = []
            self.pill.position_dragged.connect(lambda off: (emitted.append(off), db.set_setting("pill_position", f"{off[0]},{off[1]}")))
            pill = self.pill
            screen = QApplication.primaryScreen()
            geo = screen.availableGeometry()
            # Start: bottom-center-ish free spot away from edges for a clean drag start
            pill._docked_edge = None
            start = QPoint(geo.x() + 300, geo.y() + 300)
            pill.move(start)
            centre_local = pill._pill_rect().center()
            press_global = QPointF(pill.pos()) + centre_local
            pill.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, centre_local, press_global, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton))
            # Move near top-center of the real (offscreen) screen geometry
            target_top = pill._edge_center_pos("top", geo)
            move_global = QPointF(target_top) + centre_local
            pill.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, centre_local + (move_global - press_global), move_global, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
            self.assertTrue(pill._dragging)
            self.assertEqual(pill.cursor().shape(), Qt.CursorShape.ClosedHandCursor)
            self.assertEqual(pill._state, "recording")  # drag never interrupts recording state
            pill.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, centre_local, move_global, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton))
            self.assertEqual(pill._docked_edge, "top")
            self.assertEqual(pill.pos(), target_top)
            # Preview bubble below the pill at Top-Center (not off-screen above)
            self.assertGreater(pill._preview_rect().top(), pill._pill_rect().height() - pill._pill_rect().bottom())
            self.assertGreater(pill._preview_rect().top(), pill._pill_rect().top())
            # Persisted via signal -> DB exactly like __main__
            self.assertTrue(emitted)
            self.assertEqual(db.get_setting("pill_position"), f"{emitted[-1][0]},{emitted[-1][1]}")
            self.assertEqual(pill.saved_offset(), emitted[-1])
            # Reset -> bottom-center, dock cleared, preview back above
            pill.reset_position()
            self.assertIsNone(pill.saved_offset())
            self.assertIsNone(pill._docked_edge)
            self.assertEqual(pill.pos(), pill._edge_center_pos("bottom", geo))
            self.assertEqual(pill._preview_rect().top(), 0.0)

    def test_saved_top_offset_restores_preview_below(self) -> None:
        pill = self.pill
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        top = pill._edge_center_pos("top", geo)
        pill.set_saved_offset((top.x() - geo.x(), top.y() - geo.y()))
        self.assertEqual(pill._docked_edge, "top")
        self.assertGreater(pill._preview_rect().top(), 0)


if __name__ == "__main__":
    unittest.main()
