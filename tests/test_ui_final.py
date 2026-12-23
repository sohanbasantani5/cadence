"""Regression tests for the Home list and minimize/restore fixes (offscreen Qt)."""
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class TestHomeFeedAndMinimize(unittest.TestCase):
    def _window(self):
        from PySide6.QtWidgets import QApplication
        from cadence.core.database import Database
        from cadence.ui.main_window import MainWindow

        QApplication.instance() or QApplication([])
        tmp = tempfile.mkdtemp()
        db = Database(Path(tmp) / "t.db")
        for i in range(3):
            db.create_transcription("a.wav", 5000, clean_text=f"entry {i}", raw_text=f"entry {i}",
                                   status="completed", target_app="chrome.exe")
        return MainWindow(db, on_retry=lambda x: None, on_history_changed=lambda: None,
                          on_dictionary_changed=lambda: None, on_open_window=lambda: None)

    def test_repeated_refresh_does_not_stack_old_rows(self) -> None:
        from cadence.ui.widgets import HomeFeedCard

        window = self._window()
        for _ in range(5):  # Skip / Recover trigger several refreshes in a row, without processing events
            window.refresh_history()
        self.assertEqual(len(window.findChildren(HomeFeedCard)), 3)
        window.close()

    def test_minimized_window_keeps_page_margins(self) -> None:
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QResizeEvent

        window = self._window()
        window.resize(1180, 760)
        window.show()
        def snapshot():
            out = []
            for _page, layout, _ in window._dynamic_pages:
                m = layout.contentsMargins()
                out.append((m.left(), m.top(), m.right(), m.bottom()))
            return out

        before = snapshot()
        window.resize(60, 40)  # the tiny size Windows sends while minimizing
        window.resizeEvent(QResizeEvent(QSize(60, 40), QSize(1180, 760)))
        after = snapshot()
        self.assertEqual(before, after)
        window.close()


if __name__ == "__main__":
    unittest.main()
