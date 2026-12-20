"""Round-7 fixes ONLY: flat Recover indicator, dirty-flag tab caching, heard -> write-as rules."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar

_app = QApplication.instance() or QApplication([])

from cadence.config import ThemeMode, set_theme_mode
from cadence.core.cleaner import TranscriptCleaner, user_phonetic_rules
from cadence.core.database import Database
from cadence.ui.main_window import MainWindow
from cadence.ui.widgets import HomeFeedCard, RecoverIndicator


def _pump() -> None:
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


def _window(tmp: str) -> MainWindow:
    return MainWindow(
        Database(Path(tmp) / "test.db"),
        on_retry=lambda i: None, on_history_changed=lambda: None,
        on_dictionary_changed=lambda: None, on_open_window=lambda: None,
    )


class TestRecoverIndicator(unittest.TestCase):
    def setUp(self) -> None:
        set_theme_mode(ThemeMode.WARM_CREAM)

    def _card(self, db: Database) -> HomeFeedCard:
        db.create_transcription("x.wav", 1000, status="processing")
        entry = db.list_transcriptions()[0]
        card = HomeFeedCard(
            entry, on_copy=lambda t: None, on_retry=lambda i: None,
            on_delete=lambda i: None, on_play=lambda p: False, on_toast=lambda m: None,
        )
        card.resize(600, 80)
        card.show()
        _pump()
        return card

    def test_flat_indigo_indicator_no_black_stripes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            card = self._card(db)
            try:
                bars = card.findChildren(RecoverIndicator)
                self.assertEqual(len(bars), 1)
                bar = bars[0]
                self.assertIsInstance(bar, QProgressBar)  # API-compatible with the old widget
                self.assertTrue(bar.autoFillBackground())
                self.assertFalse(bar.testAttribute(Qt.WidgetAttribute.WA_StyledBackground))
                self.assertEqual(bar.height(), 4)
                img = bar.grab().toImage()
                self.assertGreater(img.width(), 100)
                indigo = QColor(RecoverIndicator.INDIGO)
                track = QColor(RecoverIndicator.track_color())
                saw_indigo = saw_track = False
                for y in range(img.height()):
                    for x in range(img.width()):
                        c = img.pixelColor(x, y)
                        if c.alpha() == 0:
                            continue
                        rgb = (c.red(), c.green(), c.blue())
                        self.assertNotEqual(rgb, (0, 0, 0), f"black pixel at {x},{y}")  # no black stripes
                        if abs(c.red() - indigo.red()) < 8 and abs(c.green() - indigo.green()) < 8 and abs(c.blue() - indigo.blue()) < 8:
                            saw_indigo = True
                        if abs(c.red() - track.red()) < 4 and abs(c.green() - track.green()) < 4 and abs(c.blue() - track.blue()) < 4:
                            saw_track = True
                self.assertTrue(saw_indigo, "indigo #6366F1 chunk never painted")
                self.assertTrue(saw_track, "solid track never painted")
                texts = [l.text() for l in card.findChildren(QLabel)]
                self.assertIn("Recovering transcription...", texts)
            finally:
                card.close(); card.deleteLater(); _pump()

    def test_espresso_track_colour(self) -> None:
        set_theme_mode(ThemeMode.WARM_ESPRESSO)
        try:
            self.assertEqual(RecoverIndicator.track_color(), "#3A332E")
        finally:
            set_theme_mode(ThemeMode.WARM_CREAM)
        self.assertEqual(RecoverIndicator.track_color(), "#E8E3DC")


class TestTabCaching(unittest.TestCase):
    def test_tab_cycle_does_not_rebuild_clean_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.show(); _pump()
            # First visit renders each tab once (meetings starts dirty).
            for index in (1, 2, 0):
                window._switch_page(index)
                _pump()
            counters = {}
            for name in ("refresh_history", "refresh_meetings", "refresh_dictionary"):
                counters[name] = MagicMock(wraps=getattr(window, name))
                setattr(window, name, counters[name])
            durations = []
            for index in (1, 2, 0, 1, 0):
                start = time.perf_counter()
                window._switch_page(index)
                durations.append(time.perf_counter() - start)
            for name, mock in counters.items():
                self.assertEqual(mock.call_count, 0, f"{name} rebuilt a clean tab")
            self.assertLess(sorted(durations)[len(durations) // 2], 0.010, "tab switch slower than 10ms")
            # Data change -> page marked dirty -> exactly one rebuild on next visit.
            window._mark_page_dirty("home")
            window._switch_page(0)
            self.assertEqual(counters["refresh_history"].call_count, 1)
            window._switch_page(1)
            self.assertEqual(counters["refresh_history"].call_count, 1)
            window.close()

    def test_refresh_clears_dirty_and_search_marks_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window._mark_page_dirty("home")
            self.assertTrue(window._page_dirty["home"])
            window.refresh_history()
            self.assertFalse(window._page_dirty["home"])
            window.close()


class TestHeardWriteAsRules(unittest.TestCase):
    def test_rule_saved_and_applied_in_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            db.add_dictionary_word("open mouse bot -> OpenMausBot", category="manual")
            db._sync_dictionary_notes()
            words = db.get_dictionary_words_list()
            self.assertIn("open mouse bot -> OpenMausBot", words)
            self.assertIn("open mouse bot -> OpenMausBot", db.notes_path.read_text(encoding="utf-8"))
            self.assertEqual(user_phonetic_rules(words), {"open mouse bot": "OpenMausBot"})

            cleaner = TranscriptCleaner()
            cleaner._complete = lambda *a, **k: '{"cleaned_text": "open mouse bot rocks", "new_terms": [], "uncertain_terms": []}'
            result = cleaner.clean(
                "open mouse bot rocks", dictionary_words=words, target_app="",
                settings={"llm_enabled": "true", "llm_api_key": "dummy"},
            )
            self.assertEqual(result.cleaned_text, "OpenMausBot rocks")
            cleaner.close()

    def test_rule_applies_without_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            db.add_dictionary_word("open mouse bot -> OpenMausBot", category="manual")
            cleaner = TranscriptCleaner()
            result = cleaner.clean(
                "open mouse bot", dictionary_words=db.get_dictionary_words_list(), target_app="",
                settings={"llm_enabled": "false"},
            )
            self.assertEqual(result.cleaned_text, "OpenMausBot.")
            cleaner.close()

    def test_ui_spelling_mode_adds_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.show(); _pump()
            window._set_dict_add_mode("spelling")
            self.assertFalse(window._dict_rule_row.isHidden())  # page itself is not current yet
            window._dict_heard_input.setText("open mouse bot")
            window._dict_write_input.setText("OpenMausBot")
            window._dict_add_btn.click()
            _pump()
            self.assertIn("open mouse bot -> OpenMausBot", window.db.get_dictionary_words_list())
            self.assertEqual(window._toast_label.text(), "Saved to dictionary: open mouse bot -> OpenMausBot")
            window.close()

    def test_edit_existing_word_into_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("OpenMouseBot")
            word = next(w for w in window.db.list_dictionary() if w.word == "OpenMouseBot")
            self.assertIsNone(window.db.update_dictionary_word(word.id, "open mouse bot -> OpenMausBot"))
            words = window.db.get_dictionary_words_list()
            self.assertIn("open mouse bot -> OpenMausBot", words)
            self.assertNotIn("OpenMouseBot", words)
            rule = next(w for w in window.db.list_dictionary() if w.word == "open mouse bot -> OpenMausBot")
            bad = window.db.update_dictionary_word(rule.id, "open mouse bot -> ")
            self.assertIsNotNone(bad)  # both sides required
            window.close()


if __name__ == "__main__":
    unittest.main()
