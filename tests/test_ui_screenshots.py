"""Visual verification: render real PNG screenshots with QWidget.grab().save()
for Home (1020x700 + 1920x1080), Dictionary, Settings Profile and Settings Engine,
and assert the rendered layout (geometry + pixels) before declaring done."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication

_app = QApplication.instance() or QApplication([])

from cadence.config import ThemeMode, set_theme_mode, set_ui_font_family
from cadence.core.database import Database
from cadence.ui.main_window import MainWindow, SettingsDialog
from cadence.ui.theme import apply_tooltip_palette, build_stylesheet


def _setup_real_styling() -> None:
    """Mirror __main__: register bundled Satoshi + apply the real Warm Cream QSS."""
    from PySide6.QtGui import QFontDatabase

    fonts_dir = Path(__file__).resolve().parents[1] / "cadence" / "assets" / "fonts"
    family = "Satoshi"
    for name in ("Satoshi-Regular.ttf", "Satoshi-Medium.ttf", "Satoshi-Bold.ttf", "Satoshi-Black.ttf"):
        path = fonts_dir / name
        if path.is_file():
            fid = QFontDatabase.addApplicationFont(str(path))
            if fid >= 0 and name.startswith("Satoshi-Regular"):
                fams = QFontDatabase.applicationFontFamilies(fid)
                if fams:
                    family = fams[0]
    set_ui_font_family(family)
    set_theme_mode(ThemeMode.WARM_CREAM)
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet(build_stylesheet(ThemeMode.WARM_CREAM))
        apply_tooltip_palette(ThemeMode.WARM_CREAM)

SHOT_DIR = Path(os.environ.get("CADENCE_SHOT_DIR", r"C:\Users\sohan\AppData\Local\Temp\opencode\cadence_shots"))


def _pump() -> None:
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


def _save(widget, name: str) -> Path:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = SHOT_DIR / name
    ok = widget.grab().save(str(path), "PNG")
    assert ok, f"grab().save() failed for {name}"
    assert path.is_file() and path.stat().st_size > 5000, f"screenshot suspiciously small: {path}"
    return path


def _right_in_page(page, widget) -> int:
    return widget.mapTo(page, page.rect().topLeft()).x() + widget.width()


def _left_in_page(page, widget) -> int:
    return widget.mapTo(page, page.rect().topLeft()).x()


class TestScreenshots(unittest.TestCase):
    def test_render_and_verify_all_views(self) -> None:
        _setup_real_styling()
        shots: dict[str, Path] = {}
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "shots.db")
            db.set_setting("user_name", "Sohan")
            for i in range(6):
                db.create_transcription(f"a{i}.wav", 42000, clean_text=f"Dictation number {i} about worse meetings and better coffee plans", status="completed")
            for word in ("Nuama", "Parakeet", "Wispr", "Cadence", "Groq", "whispering"):
                db.add_dictionary_word(word)
            db.update_lifetime_stats_on_dictation(42, 180000)

            window = MainWindow(db, on_retry=lambda i: None, on_history_changed=lambda: None,
                                on_dictionary_changed=lambda: None, on_open_window=lambda: None)
            try:
                # ---- Home at 1020x700 (small restored) ----
                window.resize(1020, 700)
                window.show(); _pump()
                window._switch_page(0); _pump()
                shots["home_1020x700"] = _save(window, "home_1020x700.png")
                rail_left = _left_in_page(window._home_page, window._home_stats_column)
                self.assertLessEqual(_right_in_page(window._home_page, window._search_input), rail_left)
                self.assertLessEqual(_right_in_page(window._home_page, window._feed_card), rail_left)
                self.assertEqual(window._home_stats_column.width(), 230)
                self.assertGreaterEqual(window._home_left_column.width(), 380)

                # ---- Home at 1920x1080 (maximized) ----
                window.resize(1920, 1080); _pump()
                window._switch_page(0); _pump()
                shots["home_1920x1080"] = _save(window, "home_1920x1080.png")
                self.assertGreaterEqual(window._home_left_column.width(), 720)
                rail_left = _left_in_page(window._home_page, window._home_stats_column)
                self.assertLessEqual(_right_in_page(window._home_page, window._search_input), rail_left)

                # ---- Dictionary ----
                window.resize(1280, 800); _pump()
                window._switch_page(1); _pump()
                shots["dictionary"] = _save(window, "dictionary.png")
                self.assertGreater(window._dict_list.count(), 3)

                # ---- Settings -> Profile ----
                dialog = SettingsDialog(db, window)
                dialog.resize(1100, 750)
                dialog.show(); _pump()
                dialog._switch_settings_tab(0); _pump()
                shots["settings_profile"] = _save(dialog, "settings_profile.png")
                self.assertEqual([b.text() for b in dialog._pill_position_buttons.values()],
                                 ["Bottom", "Top", "Left", "Right"])

                # ---- Settings -> Engine & AI ----
                dialog._switch_settings_tab(1); _pump()
                shots["settings_engine"] = _save(dialog, "settings_engine.png")
                self.assertIsNotNone(dialog._asr_provider)

                dialog.close()
            finally:
                window.close()
                _pump()

        # Every rendered PNG is non-blank with real content (many distinct colours)
        from PySide6.QtGui import QImage
        for name, path in shots.items():
            img = QImage(str(path))
            self.assertFalse(img.isNull(), name)
            self.assertGreater(img.width(), 800, name)
            colours = set()
            for y in range(0, img.height(), 7):
                for x in range(0, img.width(), 7):
                    c = img.pixelColor(x, y)
                    colours.add((c.red() // 16, c.green() // 16, c.blue() // 16))
            self.assertGreater(len(colours), 15, f"{name} looks blank/flat: {len(colours)} colour buckets")
            print(f"SHOT {name}: {path} {img.width()}x{img.height()} colours={len(colours)}")


if __name__ == "__main__":
    unittest.main()
