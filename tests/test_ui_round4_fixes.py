"""Round-4 fixes: centered layout, crisp icons/tooltips, scrollbars, live shortcuts,
dictionary editing, Account removal, mic auto-follow. Real Qt widgets, real key events."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea

_app = QApplication.instance() or QApplication([])

from cadence.config import DEFAULT_SETTINGS, ThemeMode
from cadence.core import audio as audio_mod
from cadence.core.audio import SYSTEM_DEFAULT_MIC_LABEL, AudioRecorder
from cadence.core.database import Database
from cadence.core.hotkeys import GlobalHotkeyManager
from cadence.ui.icons import IconName, crisp_ink, nav_icon
from cadence.ui.main_window import MainWindow, SettingsDialog
from cadence.ui.theme import build_stylesheet
from cadence.ui.widgets import DictionaryRow, FeedIconButton, ShortcutRecorderButton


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


class _FakeController:
    def __init__(self) -> None:
        self.reloads = 0
        self.suspended: list[bool] = []

    def reload_hotkeys(self) -> None:
        self.reloads += 1

    def set_hotkeys_suspended(self, suspended: bool) -> None:
        self.suspended.append(suspended)


def _press(widget, key, modifiers=Qt.KeyboardModifier.NoModifier):
    event = QKeyEvent(QEvent.Type.KeyPress, int(key), modifiers)
    widget.keyPressEvent(event)
    _pump()


class TestCenteredLayout(unittest.TestCase):
    def test_dynamic_margins_full_width_pages(self) -> None:
        # Round-5: stretch-centering squeezed pages; dynamic side margins replace it.
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.resize(1920, 1080)
            window.show()
            _pump()
            window._switch_page(0)
            _pump()
            self.assertGreaterEqual(window._home_left_column.width(), 720)
            self.assertEqual(window._home_stats_column.width(), 230)
            self.assertGreaterEqual(window._home_layout.contentsMargins().left(), 36)
            window._switch_page(3)  # Models (Home, Meetings, Dictionary precede it)
            _pump()
            cards = [w for w in window._page_models.findChildren(type(window._page_models)) if w.objectName() == "ModelCard"]
            self.assertTrue(cards)
            self.assertGreaterEqual(cards[0].width(), 850)
            window.close()


class TestCrispIconsAndTooltips(unittest.TestCase):
    def test_sidebar_icons_18px_1p7_stroke_high_contrast(self) -> None:
        for name in (IconName.HOME, IconName.DICTIONARY, IconName.MODELS, IconName.SHORTCUTS, IconName.SETTINGS):
            icon = nav_icon(name)
            self.assertEqual(icon.width(), 18, name)
            self.assertEqual(icon.height(), 18, name)
            self.assertEqual(icon._stroke_px, 1.7, name)
            self.assertEqual(icon.current_color(), crisp_ink(), name)
        from cadence.config import THEME

        expected = "#FAF8F5" if THEME.mode == ThemeMode.WARM_ESPRESSO else "#1C1917"
        self.assertEqual(crisp_ink(), expected)

    def test_feed_icons_consistent_outline_geometry(self) -> None:
        self.assertEqual(FeedIconButton.SIZE, 30)
        self.assertEqual(FeedIconButton.GLYPH, 16)
        self.assertEqual(FeedIconButton.STROKE, 1.6)
        play = FeedIconButton("play", "Play saved audio")
        stop = FeedIconButton("stop", "Stop playback")
        copy_btn = FeedIconButton("copy", "Copy transcript")
        more = FeedIconButton("more", "More actions")
        for btn, tip in ((play, "Play saved audio"), (stop, "Stop playback"), (copy_btn, "Copy transcript"), (more, "More actions")):
            self.assertEqual(btn.toolTip(), tip)  # single native tooltip, no custom popup text
            self.assertEqual(btn.width(), 30)
        # Outline play: triangle centre shows button background, not ink.
        # Filled stop: square centre IS ink.
        from cadence.config import THEME
        from PySide6.QtGui import QColor

        play.show(); stop.show(); _pump()
        play_img = play.grab().toImage()
        stop_img = stop.grab().toImage()
        ink = QColor(THEME.text_primary)
        play_centre = play_img.pixelColor(13, 15)
        stop_centre = stop_img.pixelColor(15, 15)
        self.assertNotEqual((play_centre.red(), play_centre.green(), play_centre.blue()), (ink.red(), ink.green(), ink.blue()))
        self.assertEqual((stop_centre.red(), stop_centre.green(), stop_centre.blue()), (ink.red(), ink.green(), ink.blue()))

    def test_tooltip_qss_single_crisp_pill(self) -> None:
        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            qss = build_stylesheet(mode)
            block = qss.split("QToolTip {", 1)[1].split("}", 1)[0]
            self.assertIn("border: 1px solid", block)
            self.assertIn("border-radius: 6px", block)
            self.assertIn("padding: 4px 8px", block)


class TestScrollbars(unittest.TestCase):
    def test_qss_visible_styled_bars_both_themes(self) -> None:
        cream = build_stylesheet(ThemeMode.WARM_CREAM)
        self.assertIn("width: 6px", cream.split("QScrollBar:vertical {", 1)[1].split("}", 1)[0])
        self.assertIn("background: transparent", cream.split("QScrollBar:vertical {", 1)[1].split("}", 1)[0])
        self.assertIn("#C2B9AE", cream.split("QScrollBar::handle:vertical {", 1)[1].split("}", 1)[0])
        self.assertIn("#8F8579", cream.split("QScrollBar::handle:vertical:hover {", 1)[1].split("}", 1)[0])
        self.assertIn("min-height: 44px", cream.split("QScrollBar::handle:vertical {", 1)[1].split("}", 1)[0])
        arrows = cream.split("QScrollBar::add-line:vertical", 1)[1].split("}", 1)[0]
        self.assertIn("height: 0px", arrows)
        espresso = build_stylesheet(ThemeMode.WARM_ESPRESSO)
        self.assertIn("#5A524B", espresso.split("QScrollBar::handle:vertical {", 1)[1].split("}", 1)[0])
        self.assertIn("#7A7067", espresso.split("QScrollBar::handle:vertical:hover {", 1)[1].split("}", 1)[0])

    def test_every_scroll_area_configured_and_wheel_scrolls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            for i in range(40):
                window.db.add_dictionary_word(f"term{i}")
            window.refresh_dictionary()
            window.resize(1200, 700)
            window.show()
            window._switch_page(2)  # Dictionary (Meetings occupies index 1)
            _pump()
            dialog = SettingsDialog(window.db, window)
            for area in [window, dialog]:
                for scroll in area.findChildren(QScrollArea):
                    self.assertTrue(scroll.widgetResizable(), scroll.objectName())
                    self.assertEqual(scroll.verticalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAsNeeded, scroll.objectName())
            scroll = window.findChild(QScrollArea, "DictionaryScroll")
            self.assertIsNotNone(scroll)
            bar = scroll.verticalScrollBar()
            self.assertGreater(bar.maximum(), 0)
            self.assertEqual(bar.value(), 0)
            event = QWheelEvent(
                QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, -240),
                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase, False,
            )
            QApplication.sendEvent(scroll.viewport(), event)
            _pump()
            self.assertGreater(bar.value(), 0)
            dialog.close(); window.close()


class TestLiveShortcuts(unittest.TestCase):
    def test_main_page_recorder_saves_db_reloads_hook_and_toasts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            fake = _FakeController()
            window._controller = fake
            window.show(); _pump()
            btn = window._shortcut_buttons["hotkey_toggle"][0]
            self.assertIsInstance(btn, ShortcutRecorderButton)
            btn.click()
            self.assertTrue(btn.is_recording())
            self.assertEqual(btn.text(), "Press new shortcut...")
            _press(btn, Qt.Key.Key_Space, Qt.KeyboardModifier.AltModifier)
            self.assertFalse(btn.is_recording())
            self.assertEqual(window.db.get_setting("hotkey_toggle"), "alt+space")
            self.assertEqual(btn.text(), "ALT + SPACE")
            self.assertEqual(fake.reloads, 1)
            self.assertEqual(fake.suspended, [True, False])
            self.assertEqual(window._toast_label.text(), "Shortcut updated")

    def test_esc_cancels_capture_without_saving(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window._controller = _FakeController()
            window.show(); _pump()
            btn = window._shortcut_buttons["hotkey_hold"][0]
            before = window.db.get_setting("hotkey_hold")
            btn.click()
            _press(btn, Qt.Key.Key_Escape)
            self.assertFalse(btn.is_recording())
            self.assertEqual(window.db.get_setting("hotkey_hold"), before)

    def test_settings_recorder_and_cancel_key_rebind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            fake = _FakeController()
            window._controller = fake
            window.show(); _pump()
            # Shortcuts live on the main sidebar page (removed from Settings).
            btn = window._shortcut_buttons["hotkey_open_app"][0]
            self.assertIsInstance(btn, ShortcutRecorderButton)
            btn.click()
            _press(btn, Qt.Key.Key_F10, Qt.KeyboardModifier.AltModifier)
            self.assertEqual(window.db.get_setting("hotkey_open_app"), "alt+f10")
            self.assertGreaterEqual(fake.reloads, 1)
            self.assertEqual(btn.shortcut(), "alt+f10")
            # Cancel action itself may bind Esc
            cancel_btn = window._shortcut_buttons["hotkey_cancel"][0]
            cancel_btn.click()
            _press(cancel_btn, Qt.Key.Key_Escape)
            self.assertEqual(window.db.get_setting("hotkey_cancel"), "esc")
            window.close()

    def test_reset_to_defaults_button(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.set_setting("hotkey_toggle", "alt+space")
            window.reset_shortcuts()
            self.assertEqual(window.db.get_setting("hotkey_toggle"), DEFAULT_SETTINGS["hotkey_toggle"])
            self.assertEqual(window._shortcut_buttons["hotkey_toggle"][0].shortcut(), "ctrl+2")
            window.close()

    def test_live_hook_dispatches_with_new_binding(self) -> None:
        fired: list[str] = []
        manager = GlobalHotkeyManager(
            on_hold_start=lambda: fired.append("hold"), on_hold_stop=lambda: fired.append("hold_stop"),
            on_toggle=lambda: fired.append("toggle"), on_cancel=lambda: fired.append("cancel"),
            on_copy_last=lambda: fired.append("copy"), on_open_app=lambda: fired.append("open"),
            is_recording_fn=lambda: True,
        )
        manager.update_bindings({"toggle": "alt+space", "cancel": "esc"})
        VK_LALT, VK_SPACE, VK_ESC = 0xA4, 0x20, 0x1B
        manager._handle_key_event(VK_LALT, is_down=True, is_up=False)  # modifier alone: tracked, not dispatched
        self.assertTrue(manager._handle_key_event(VK_SPACE, is_down=True, is_up=False))
        manager._handle_key_event(VK_SPACE, is_down=False, is_up=True)
        manager._handle_key_event(VK_LALT, is_down=False, is_up=True)
        self.assertTrue(manager._handle_key_event(VK_ESC, is_down=True, is_up=False))
        _pump()
        # Callbacks run on daemon threads; give them a moment via event processing loop spins
        import time
        for _ in range(50):
            if len(fired) >= 2:
                break
            time.sleep(0.02)
        self.assertIn("toggle", fired)
        self.assertIn("cancel", fired)
        # Suspended (recorder capturing): nothing dispatches
        fired.clear()
        manager.set_suspended(True)
        self.assertFalse(manager._handle_key_event(VK_ESC, is_down=True, is_up=False))
        manager.set_suspended(False)


class TestDictionaryEditing(unittest.TestCase):
    def test_inline_edit_updates_db_notes_ui_and_toast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("Nuvama")
            window.db.add_dictionary_word("Otherword")
            window.refresh_dictionary()
            window.show(); _pump()
            rows = [r for r in window.findChildren(DictionaryRow) if r.word.word == "Nuvama"]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row._edit_btn.toolTip(), "Edit word")
            row._edit_btn.click()
            self.assertTrue(row.is_editing())
            dialog = row._dialog
            self.assertEqual(dialog.windowTitle(), "Edit word")  # a single word: one box
            self.assertEqual(dialog.word_input.text(), "Nuvama")
            dialog.word_input.setText("Nuama Wealth")
            self.assertIsNone(dialog.accept_edit())
            words = window.db.get_dictionary_words_list()
            self.assertIn("Nuama Wealth", words)
            self.assertNotIn("Nuvama", words)
            notes = window.db.notes_path.read_text(encoding="utf-8")
            self.assertIn("Nuama Wealth", notes)
            self.assertNotIn("Nuvama", notes)
            self.assertEqual(window._toast_label.text(), "Word updated")
            _pump()
            refreshed = [r for r in window.findChildren(DictionaryRow) if r.word.word == "Nuama Wealth"]
            self.assertEqual(len(refreshed), 1)
            window.close()

    def test_edit_rejects_duplicate_and_esc_cancels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("Alpha")
            window.db.add_dictionary_word("Beta")
            window.refresh_dictionary(); _pump()
            row = [r for r in window.findChildren(DictionaryRow) if r.word.word == "Alpha"][0]
            row.begin_edit()
            row._dialog.word_input.setText("Beta")
            self.assertIn("already", row._dialog.accept_edit())
            self.assertTrue(row.is_editing())  # stays open with the error
            self.assertIn("already", row._dialog.error_label.text())
            row.cancel_edit()
            _pump()
            self.assertFalse(row.is_editing())
            self.assertIn("Alpha", window.db.get_dictionary_words_list())
            window.close()

    def test_rule_edit_shows_two_boxes_and_saves_both(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("grok api -> groq api")
            window.refresh_dictionary(); _pump()
            row = [r for r in window.findChildren(DictionaryRow) if "grok" in r.word.word][0]
            self.assertIn("\u2192", row._word_lbl.text())  # shown as "heard \u2192 written"
            row.begin_edit()
            dialog = row._dialog
            self.assertEqual(dialog.windowTitle(), "Edit replacement")
            self.assertEqual((dialog.heard_input.text(), dialog.write_input.text()), ("grok api", "groq api"))
            dialog.write_input.setText("")
            self.assertEqual(dialog.accept_edit(), "Fill in both boxes.")
            dialog.write_input.setText("Groq API")
            self.assertIsNone(dialog.accept_edit())
            self.assertIn("grok api -> Groq API", window.db.get_dictionary_words_list())
            window.close()

    def test_correct_a_spelling_mode_shows_two_boxes_on_the_add_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window._set_dict_add_mode("spelling")
            self.assertFalse(window._dict_rule_row.isHidden())
            self.assertTrue(window._dict_input.isHidden())  # no extra shortcut line
            window._set_dict_add_mode("single")
            self.assertTrue(window._dict_rule_row.isHidden())
            self.assertFalse(window._dict_input.isHidden())
            window.close()

    def test_double_click_starts_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("Gamma")
            window.refresh_dictionary(); _pump()
            row = [r for r in window.findChildren(DictionaryRow) if r.word.word == "Gamma"][0]
            event = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(5, 5), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            row.mouseDoubleClickEvent(event)
            self.assertTrue(row.is_editing())
            window.close()


class TestAccountRemoved(unittest.TestCase):
    def test_no_account_button_anywhere_in_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            dialog = SettingsDialog(window.db, window)
            texts = [b.text() for b in dialog.findChildren(QPushButton)]
            self.assertNotIn("Account", texts)
            self.assertIn("Plans", texts)
            self.assertEqual(len(dialog._pages), 5)
            self.assertEqual([b.text() for b in dialog._tabs], ["Profile", "Engine && AI", "Microphone", "Sound Cues", "Plans"])
            dialog.close(); window.close()


class _FakeSD:
    """Minimal sounddevice stand-in: default device name is mutable (headphone switch)."""

    def __init__(self) -> None:
        self.default_name = "Laptop Mic"
        self.devices = [
            {"name": "Laptop Mic", "max_input_channels": 1, "default_samplerate": 48000.0, "hostapi": 0},
            {"name": "Headset Mic", "max_input_channels": 1, "default_samplerate": 48000.0, "hostapi": 0},
        ]

    def query_devices(self, device=None, kind=None):
        if kind == "input" or device is None and kind is None and not isinstance(device, int):
            if kind == "input":
                for d in self.devices:
                    if d["name"] == self.default_name:
                        return d
                return self.devices[0]
        if isinstance(device, int):
            return self.devices[device]
        return self.devices

    def check_input_settings(self, **_kw) -> None:
        return None

    def query_hostapis(self):
        return [{"name": "Windows WASAPI"}]


class TestMicAutoFollow(unittest.TestCase):
    def test_combo_top_item_and_default_setting(self) -> None:
        self.assertEqual(DEFAULT_SETTINGS["audio_device_name"], SYSTEM_DEFAULT_MIC_LABEL)
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            dialog = SettingsDialog(window.db, window)
            combo = dialog._mic_combo
            self.assertEqual(combo.itemText(0), SYSTEM_DEFAULT_MIC_LABEL)
            self.assertIsNone(combo.itemData(0))
            self.assertEqual(combo.currentIndex(), 0)
            combo.setCurrentIndex(0)
            dialog._apply_mic()
            self.assertEqual(window.db.get_setting("audio_device_name"), SYSTEM_DEFAULT_MIC_LABEL)
            self.assertEqual(window.db.get_setting("audio_device_index"), "")
            dialog.close(); window.close()

    def test_auto_follow_resolves_new_default_after_headphone_switch(self) -> None:
        fake = _FakeSD()
        with patch.object(audio_mod, "sd", fake):
            recorder = AudioRecorder(device_name=SYSTEM_DEFAULT_MIC_LABEL)
            self.assertEqual(recorder.device_name, "")  # normalized to system default
            self.assertIsNone(recorder._resolve_device())
            plan = recorder._build_plan()
            self.assertIsNotNone(plan)
            self.assertEqual(plan.name, "Laptop Mic")
            self.assertIsNone(plan.device)
            fake.default_name = "Headset Mic"  # headphones plugged in
            self.assertEqual(recorder.current_default_device_name(), "Headset Mic")
            plan2 = recorder._build_plan()  # rebuilt per recording: follows the new default
            self.assertEqual(plan2.name, "Headset Mic")
            self.assertFalse(plan2.fallback)

    def test_manual_mic_missing_falls_back_to_default(self) -> None:
        fake = _FakeSD()
        with patch.object(audio_mod, "sd", fake):
            recorder = AudioRecorder(device_index=99, device_name="Unplugged Mic")
            self.assertEqual(recorder._resolve_device(), -1)
            plan = recorder._build_plan()
            self.assertIsNotNone(plan)
            self.assertTrue(plan.fallback)
            self.assertIsNone(plan.device)
            self.assertEqual(plan.name, "Laptop Mic")


if __name__ == "__main__":
    unittest.main()
