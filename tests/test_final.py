"""Final functional + UI completion regression tests."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from shiboken6 import isValid

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
)

_app = QApplication.instance() or QApplication([])

from cadence.config import ThemeMode
from cadence.core import sounds

# Cue playback in this module must never open a real PortAudio stream: stub the device layer
# for the whole test process so background cue threads can't race teardown.
sounds.sd = MagicMock()
from cadence.core.controller import CadenceController
from cadence.core.injector import classify_browser_focus
from cadence.core.database import Database
from cadence.core.startup_registry import set_startup_enabled
from cadence.ui.main_window import MainWindow, SettingsDialog
from cadence.ui.theme import build_stylesheet
from cadence.ui.widgets import HomeFeedCard, SmoothToggleSwitch


def _window(tmp: str) -> MainWindow:
    return MainWindow(
        Database(Path(tmp) / "test.db"),
        on_retry=lambda entry_id: None,
        on_history_changed=lambda: None,
        on_dictionary_changed=lambda: None,
        on_open_window=lambda: None,
    )


def _pump() -> None:
    """Process signals and deferred widget deletions synchronously."""
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


class TestHomeSearch(unittest.TestCase):
    def test_live_search_filters_and_clear_restores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            db = window.db
            db.create_transcription("a.wav", 1000, target_app="Chrome.exe", clean_text="meeting notes")
            db.create_transcription("b.wav", 1000, target_app="Code.exe", raw_text="deploy the build")
            db.create_transcription("c.wav", 1000, target_app="Word.exe", clean_text="random thought")

            def rows() -> int:
                _pump()
                return len([
                    w for w in window.findChildren(QObject) if w.objectName() == "FeedRow"
                ])

            window.refresh_history()
            _pump()
            self.assertEqual(rows(), 3)

            for query in ("MEETING", "chrome", "deploy"):
                window._search_input.setText(query)
                _pump()
                self.assertEqual(rows(), 1, f"search {query!r}")

            window._search_input.clear()
            _pump()
            self.assertEqual(rows(), 3)
            self.assertEqual(
                window._feed_area.verticalScrollBarPolicy(),
                Qt.ScrollBarPolicy.ScrollBarAsNeeded,
            )
            window.close()


class TestDictionaryAdd(unittest.TestCase):
    def test_add_button_enter_key_and_no_word_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window._dict_input.setText("Sohan")
            window._dict_add_btn.click()
            self.assertEqual(window._dict_input.text(), "")
            self.assertIn("Sohan", window.db.get_dictionary_words_list())

            window._dict_input.setText("Parakeet v3")
            window._dict_input.returnPressed.emit()
            self.assertEqual(window._dict_input.text(), "")
            self.assertIn("Parakeet v3", window.db.get_dictionary_words_list())

            for i in range(60):
                window._dict_input.setText(f"term{i:03d}")
                window._dict_input.returnPressed.emit()
            words = window.db.get_dictionary_words_list()
            self.assertGreaterEqual(len(words), 62)
            for word in words[:20]:
                row = next(
                    w for w in window.findChildren(QObject)
                    if w.objectName() == "DictionaryRow"
                    and getattr(w, "word", None)
                    and w.word.word == word
                )
                window._pin_dictionary_word(row.word.id)
            _pump()
            self.assertEqual(
                len([
                    w for w in window.findChildren(QObject)
                    if w.objectName() == "DictionaryRow"
                ]),
                len(words),
            )
            window.close()

    def test_dictionary_search_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.add_dictionary_word("alpha")
            window.db.add_dictionary_word("beta")
            total = len(window.db.get_dictionary_words_list())
            window._dict_search.setText("ALP")
            _pump()
            rows = [
                w for w in window.findChildren(QObject)
                if w.objectName() == "DictionaryRow"
            ]
            self.assertEqual(len(rows), 1)
            window._dict_search.clear()
            _pump()
            self.assertEqual(
                len([
                    w for w in window.findChildren(QObject)
                    if w.objectName() == "DictionaryRow"
                ]),
                total,
            )
            window.close()


class TestAudioPlayback(unittest.TestCase):
    def test_play_real_wav_and_stop_purge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dictation.wav"
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(np.zeros(1600, dtype=np.int16).tobytes())

            fake = MagicMock()
            with patch.object(sounds, "winsound", fake, create=True):
                self.assertTrue(sounds.play_wav_file(str(path)))
                fake.PlaySound.assert_any_call(
                    str(path), fake.SND_FILENAME | fake.SND_ASYNC
                )
                self.assertTrue(sounds.is_playing(str(path)))
                sounds.stop_wav_file()
                fake.PlaySound.assert_any_call(None, fake.SND_PURGE)
                self.assertFalse(sounds.is_playing(str(path)))

            self.assertFalse(sounds.play_wav_file(str(Path(tmp) / "missing.wav")))


class TestSoundCuesAndLabel(unittest.TestCase):
    def test_persistent_modules_and_clean_label(self) -> None:
        for name in ("_START_WAV", "_DONE_WAV", "_CANCEL_WAV"):
            data = getattr(sounds, name)
            self.assertIsInstance(data, bytes)
            self.assertTrue(data.startswith(b"RIFF"), f"{name} is not a WAV buffer")
            self.assertGreater(len(data), 500)
        self.assertAlmostEqual(sounds.VOLUME, 0.68)
        self.assertEqual(sounds.SAMPLE_RATE, 44100)

        source = Path(
            __import__("cadence.ui.main_window", fromlist=["x"]).__file__
        ).read_text(encoding="utf-8")
        self.assertIn('"Sound Cues"', source)
        self.assertNotIn("Sound  Cues", source)

    def test_settings_tab_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            dialog = SettingsDialog(window.db, window)
            labels = [b.text() for b in dialog.findChildren(QPushButton)]
            self.assertIn("Sound Cues", labels)
            self.assertNotIn("Sound  Cues", labels)
            dialog.close()
            window.close()


class TestToast(unittest.TestCase):
    def test_copy_shows_copied_to_clipboard_toast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            with patch("cadence.ui.main_window.copy_to_clipboard"):
                window._on_copy("hello world")
            _pump()
            self.assertTrue(window._toast_label.isVisible())
            self.assertEqual(window._toast_label.text(), "Copied to clipboard")
            window._hide_toast()
            self.assertFalse(window._toast_label.isVisible())
            window.close()

    def test_copy_last_uses_only_pill_not_in_window_toast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            db.create_transcription("x.wav", 1000, clean_text="last words")
            toasts: list[str] = []
            pill_states: list[tuple] = []
            controller = CadenceController(
                db,
                on_pill_state=lambda *args: pill_states.append(args),
                on_audio_levels=lambda levels: None,
                on_history_changed=lambda: None,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
                on_toast=toasts.append,
            )
            with patch("cadence.core.controller.copy_to_clipboard"):
                controller.copy_last_transcription()
            self.assertEqual(toasts, [], "shortcut must not fire the in-window toast")
            self.assertTrue(pill_states)
            state, title, _subtitle = pill_states[-1]
            self.assertEqual(state, "done")
            self.assertIn("Copied last transcript", title)
            self.assertIn("2 words", title)


class TestSoundCuePlayback(unittest.TestCase):
    def setUp(self) -> None:
        # Never open a real PortAudio output stream from a test: the cue fallback thread
        # would otherwise race process teardown.
        stub = patch.object(sounds, "sd", MagicMock())
        stub.start()
        self.addCleanup(stub.stop)

    def test_module_chimes_are_played_from_persistent_bytes(self) -> None:
        fake = MagicMock()
        with patch.object(sounds, "winsound", fake, create=True):
            sounds.play_start_listening()
            sounds.play_done_pasted()
            sounds.play_cancel_error()
        flags = fake.SND_MEMORY | fake.SND_ASYNC
        played = [call.args for call in fake.PlaySound.call_args_list]
        self.assertIn((sounds._START_WAV, flags), played)
        self.assertIn((sounds._DONE_WAV, flags), played)
        self.assertIn((sounds._CANCEL_WAV, flags), played)


class TestLocalBadgeFont(unittest.TestCase):
    def test_local_badge_uses_display_face(self) -> None:
        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            qss = build_stylesheet(mode)
            block = qss.split("QLabel#LocalBadge {", 1)[1].split("}", 1)[0]
            self.assertIn("Satoshi", block)
            self.assertNotIn("JetBrains Mono", block)
            self.assertIn("font-weight: 600", block)
            self.assertIn("letter-spacing: 0.8px", block)


class TestStartupRegistry(unittest.TestCase):
    def test_toggle_writes_and_removes_registry_value(self) -> None:
        fake_winreg = MagicMock()
        fake_winreg.HKEY_CURRENT_USER = 1
        fake_winreg.KEY_WRITE = 2
        fake_winreg.REG_SZ = 3
        fake_winreg.OpenKey.return_value.__enter__.return_value = 7
        with patch.dict(sys.modules, {"winreg": fake_winreg}):
            self.assertTrue(set_startup_enabled(True))
            args = fake_winreg.SetValueEx.call_args.args
            self.assertEqual(args[0], 7)
            self.assertEqual(args[1], "Cadence")
            self.assertIn("pythonw.exe", args[4])
            self.assertTrue(set_startup_enabled(False))
            fake_winreg.DeleteValue.assert_called()


class TestControlAudit(unittest.TestCase):
    def test_every_control_is_connected_and_clickable_slots_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.create_transcription(
                "x.wav", 1000, clean_text="hello", target_app="Code.exe"
            )
            window.refresh_history()
            _pump()

            dialog = SettingsDialog(window.db, window)

            # Buttons with destructive/blocking/rebuilding side effects are
            # verified for connections but not clicked in this audit.
            skip_names = {
                "ModelActionBtn", "ModelDeleteBtn", "ModelDownloadBtn",
                "FeedActionBtn", "DictActionBtn", "ThemeBtn", "Browse",
                "Cancel", "Import",
                # Meetings transport/dialog controls: Start opens real audio streams,
                # Export opens a modal file dialog, Delete removes data.
                "Start", "Pause", "Stop", "Export Markdown", "Delete",
            }
            patches = [
                patch.object(window, "_download_model"),
                patch.object(window, "_delete_model"),
                patch.object(window, "_on_start_dictation"),
                patch("cadence.ui.main_window.set_startup_enabled", return_value=True),
                patch("cadence.ui.main_window.QMessageBox.information", return_value=0),
                patch("cadence.ui.main_window.QMessageBox.question", return_value=0),
                patch("cadence.ui.main_window.QMessageBox.critical", return_value=0),
                patch("cadence.ui.widgets.DictionaryImportDialog.exec", return_value=0),
                patch("cadence.ui.widgets.QFileDialog.getOpenFileName", return_value=("", "")),
                patch("cadence.core.sounds.play_test"),
                patch.object(HomeFeedCard, "_open_menu", lambda *a, **k: None),
            ]
            for p in patches:
                p.start()
            try:
                for root in (window, dialog):
                    for button in list(root.findChildren(QPushButton)):
                        if not isValid(button):
                            continue
                        if not button.isEnabled():
                            continue  # informational disabled control
                        connected = (
                            button.receivers("2clicked()") > 0
                            or button.receivers("2clicked(bool)") > 0
                        )
                        self.assertTrue(connected, f"dead button: {button.text()!r}")
                        if (
                            button.isEnabled()
                            and button.objectName() not in skip_names
                            and button.text() not in skip_names
                        ):
                            button.click()
                            QApplication.processEvents()

                    for edit in list(root.findChildren(QLineEdit)):
                        if not isValid(edit) or edit.isReadOnly():
                            continue
                        self.assertTrue(
                            edit.receivers("2textChanged(QString)") > 0
                            or edit.receivers("2returnPressed()") > 0,
                            f"dead input: {edit.objectName()!r}",
                        )

                    for combo in list(root.findChildren(QComboBox)):
                        if not isValid(combo):
                            continue
                        self.assertTrue(combo.receivers("2currentTextChanged(QString)") > 0)

                    for check in list(root.findChildren(QCheckBox)):
                        if not isValid(check):
                            continue
                        self.assertTrue(
                            check.receivers("2stateChanged(int)") > 0
                            or check.receivers("2toggled(bool)") > 0,
                            f"dead checkbox: {check.text()!r}",
                        )

                    for spin in list(root.findChildren(QSpinBox)):
                        if not isValid(spin):
                            continue
                        self.assertTrue(spin.receivers("2valueChanged(int)") > 0)
            finally:
                for p in reversed(patches):
                    p.stop()

            # Keep references alive until process teardown — widget deletion
            # after simulated clicks is owned by Qt, not by this test.
            _app._audit_window = window
            _app._audit_dialog = dialog


class TestFeedMenu(unittest.TestCase):
    def test_feed_menu_actions_are_connected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.db.create_transcription(
                "x.wav", 1000, clean_text="hello", raw_text="raw hello"
            )
            entry = window.db.list_transcriptions()[0]
            card = HomeFeedCard(
                entry,
                on_copy=lambda text: None,
                on_retry=lambda entry_id: None,
                on_delete=lambda entry_id: None,
                on_play=lambda path: True,
            )
            menu = card._build_menu(
                lambda text: None,
                lambda entry_id: None,
                lambda entry_id: None,
            )
            actions = [a for a in menu.actions() if not a.isSeparator()]
            self.assertGreaterEqual(len(actions), 3)
            for action in actions:
                self.assertGreater(action.receivers("2triggered(bool)"), 0)
            window.close()


class TestBrowserAddressBar(unittest.TestCase):
    def test_focused_address_bar_is_a_valid_paste_target(self) -> None:
        for ctype in ("EditControl", "ComboBoxControl"):
            decision = classify_browser_focus(
                "chrome.exe", ctype, "Address and search bar",
                has_keyboard_focus=True,
            )
            self.assertIsNotNone(decision)
            self.assertTrue(decision.can_paste)

        for exe in ("chrome.exe", "msedge.exe", "firefox.exe"):
            decision = classify_browser_focus(
                exe, "ComboBoxControl", "Address and search bar",
                has_keyboard_focus=True,
            )
            self.assertTrue(decision.can_paste, f"{exe} address bar should be allowed")

    def test_unfocused_browser_chrome_is_blocked(self) -> None:
        for ctype in ("WindowControl", "TabItemControl", "ToolBarControl", "ButtonControl"):
            decision = classify_browser_focus("chrome.exe", ctype, "", has_keyboard_focus=False)
            self.assertIsNotNone(decision)
            self.assertFalse(decision.can_paste, f"{ctype} should stay blocked")

        decision = classify_browser_focus(
            "chrome.exe", "EditControl", "Address and search bar",
            has_keyboard_focus=False,
        )
        self.assertFalse(decision.can_paste)


class TestSettingsNavigation(unittest.TestCase):
    def test_settings_has_no_dictionary_tab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            dialog = SettingsDialog(window.db, window)
            labels = [b.text() for b in dialog.findChildren(QPushButton)]
            self.assertNotIn("Dictionary", labels)
            # Shortcuts now live only on the main sidebar page, not inside Settings.
            self.assertNotIn("Shortcuts", labels)
            self.assertIn("Sound Cues", labels)
            dialog.close()
            window.close()

    def test_main_dictionary_page_has_add_import_and_tip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            labels = [b.text() for b in window.findChildren(QPushButton)]
            self.assertIn("Add", labels)
            self.assertIn("Import", labels)
            tip = [
                lbl.text() for lbl in window.findChildren(QLabel)
                if "from .txt" in lbl.text()
            ]
            self.assertTrue(tip)
            self.assertIn(".srt", tip[0])
            window.close()


class TestScrollbarVisibility(unittest.TestCase):
    def test_vertical_scrollbar_is_ten_pixels_and_themed(self) -> None:
        for mode, handle, hover in (
            (ThemeMode.WARM_CREAM, "#C2B9AE", "#8F8579"),
            (ThemeMode.WARM_ESPRESSO, "#5A524B", "#7A7067"),
        ):
            qss = build_stylesheet(mode)
            bar = qss.split("QScrollBar:vertical {", 1)[1].split("}", 1)[0]
            self.assertIn("width: 6px", bar)
            self.assertIn("background: transparent", bar)
            thumb = qss.split("QScrollBar::handle:vertical {", 1)[1].split("}", 1)[0]
            self.assertIn("min-height: 44px", thumb)
            self.assertIn(handle, thumb)
            hover_block = qss.split("QScrollBar::handle:vertical:hover {", 1)[1].split("}", 1)[0]
            self.assertIn(hover, hover_block)


class TestStartupToggleState(unittest.TestCase):
    def test_programmatic_setchecked_snaps_thumb(self) -> None:
        switch = SmoothToggleSwitch(False)
        switch.setChecked(True)
        self.assertTrue(switch.isChecked())
        self.assertEqual(switch._thumb_pos, 1.0)
        switch.setChecked(False)
        self.assertFalse(switch.isChecked())
        self.assertEqual(switch._thumb_pos, 0.0)
        switch.setChecked(True)
        self.assertEqual(switch._thumb_pos, 1.0)

    def test_settings_dialog_reflects_live_registry_on_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            with (
                patch("cadence.ui.main_window.is_startup_enabled", return_value=True),
                patch("cadence.ui.main_window.set_startup_enabled", return_value=True),
            ):
                dialog = SettingsDialog(window.db, window)
                self.assertTrue(dialog._startup_toggle.isChecked())
                self.assertEqual(dialog._startup_toggle._thumb_pos, 1.0)
                self.assertEqual(
                    window.db.get_all_settings().get("launch_at_startup"), "true"
                )
                dialog.close()

            with patch("cadence.ui.main_window.is_startup_enabled", return_value=False):
                reopened = SettingsDialog(window.db, window)
                self.assertFalse(reopened._startup_toggle.isChecked())
                self.assertEqual(reopened._startup_toggle._thumb_pos, 0.0)
                self.assertEqual(
                    window.db.get_all_settings().get("launch_at_startup"), "false"
                )
                reopened.close()
            window.close()


if __name__ == "__main__":
    unittest.main()
