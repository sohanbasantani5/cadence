"""Phase 2: pill colours, segmented toggle, live preview box + worker, wave gain, motion."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cadence.config import THEME
from cadence.core import controller as ctl
from cadence.core.database import Database
from cadence.ui.icons import IconName
from cadence.ui.pill import MA_NOACTIVATE, WM_MOUSEACTIVATE, FloatingPill, _PillIconButton, qcolor

_APP = QApplication.instance() or QApplication([])

LONG_TEXT = " ".join(
    ["Jahan tak mujhe pata hai, the launch is on Friday and the deck needs two more slides."] * 3
    + ["Second paragraph about the GST invoice and the Razorpay webhook retry logic."] * 3
    + ["Third paragraph: ship it, theek hai, chalte hai."] * 3
)


class TestColours(unittest.TestCase):
    def test_rgba_tokens_parse_to_valid_translucent_colours(self):
        c = qcolor("rgba(200, 75, 75, 0.12)")
        self.assertTrue(c.isValid())
        self.assertEqual((c.red(), c.green(), c.blue()), (200, 75, 75))
        self.assertEqual(c.alpha(), 31)
        self.assertFalse(QColor("rgba(200, 75, 75, 0.12)").isValid(), "Qt can't parse CSS rgba(): the old black bug")

    def test_hex_and_alpha_override(self):
        c = qcolor("#2E7D4F", 64)
        self.assertEqual((c.red(), c.green(), c.blue(), c.alpha()), (0x2E, 0x7D, 0x4F, 64))

    def _render(self, button: _PillIconButton) -> QImage:
        img = QImage(button.size(), QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor(THEME.surface))
        button.render(img)
        return img

    def test_v3_solid_chip_colours_are_never_black(self):
        # v3: bold circular chips with solid fills (not translucent tints).
        pill = FloatingPill()
        self.addCleanup(pill.close)
        cancel, confirm = pill._cancel_btn, pill._finish_btn
        for hover, pressed in ((False, False), (True, False), (True, True)):
            cancel._hover, cancel._pressed = hover, pressed
            confirm._hover, confirm._pressed = hover, pressed
            for btn in (cancel, confirm):
                chip = btn.chip_color()
                self.assertTrue(chip.isValid())
                self.assertEqual(chip.alpha(), 255)  # solid chip
                self.assertGreater(chip.lightness(), 0, f"chip is black: {chip.name()}")
                self.assertTrue(btn.glyph_color().isValid())
            px = self._render(cancel).pixelColor(4, cancel.height() // 2)
            self.assertGreater(px.lightness(), 15, f"cancel chip is black: {px.name()}")
        cancel._hover = cancel._pressed = False
        confirm._hover = confirm._pressed = False
        self.assertEqual(cancel.chip_color(), QColor("#38332E"))
        self.assertEqual(confirm.chip_color(), QColor("#FAF8F5"))

    def test_icons_keep_semantic_colour_and_hit_area(self):
        parent = FloatingPill()
        self.addCleanup(parent.close)
        b = _PillIconButton(IconName.CLOSE, parent)
        self.assertEqual((b.width(), b.height()), (_PillIconButton.SIZE, _PillIconButton.SIZE))
        self.assertEqual(_PillIconButton.SIZE, 22)  # compact chip
        self.assertEqual(b._tone(), THEME.recording)


class TestPillModes(unittest.TestCase):
    def test_static_mode_is_gone(self):
        pill = FloatingPill()
        pill.set_pill_mode("static")
        self.assertEqual(pill._pill_mode, "dynamic")
        pill.close()

    def test_static_setting_migrates_to_wave_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.db"
            Database(path).set_setting("pill_mode", "static")
            self.assertEqual(Database(path).get_setting("pill_mode"), "dynamic")

    def test_settings_segmented_toggle_persists(self):
        from cadence.ui.main_window import MainWindow, SettingsDialog

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "c.db")
            window = MainWindow(db, on_retry=lambda x: None, on_history_changed=lambda: None,
                                on_dictionary_changed=lambda: None, on_open_window=lambda: None)
            dialog = SettingsDialog(db, window)
            self.assertEqual(set(dialog._pill_mode_buttons), {"dynamic", "live_preview"})
            self.assertEqual([b.text() for b in dialog._pill_mode_buttons.values()], ["Wave Only", "Wave + Live Preview"])
            self.assertEqual(dialog.current_pill_mode(), "dynamic")
            dialog._pill_mode_buttons["live_preview"].click()
            self.assertEqual(db.get_setting("pill_mode"), "live_preview")
            self.assertEqual(dialog.current_pill_mode(), "live_preview")
            reopened = SettingsDialog(db, window)
            self.assertEqual(reopened.current_pill_mode(), "live_preview")
            for d in (dialog, reopened, window):
                d.close()


class TestLivePreviewBox(unittest.TestCase):
    def setUp(self):
        self.pill = FloatingPill()
        self.addCleanup(self.pill.close)
        self.pill.set_pill_mode("live_preview")
        self.pill.set_state("recording", "Hold · Listening", "")

    def test_box_grows_then_caps_at_340x120(self):
        self.pill.set_preview_text("hello")
        small = self.pill.height()
        self.pill.set_preview_text(LONG_TEXT)
        cap = self.pill.preview_max_height()
        self.assertLessEqual(self.pill._preview_h, cap)
        self.assertEqual(self.pill._preview_h, cap)
        self.assertLessEqual(self.pill.width(), 340)
        self.assertEqual(self.pill.height(), cap + FloatingPill.PREVIEW_GAP + FloatingPill.PILL_H)
        self.assertGreater(self.pill.height(), small)

    def test_long_text_autoscrolls_to_the_newest_line(self):
        self.pill.set_preview_text(LONG_TEXT)
        text_h = self.pill._preview_text_height(LONG_TEXT)
        inner = self.pill.preview_max_height() - 2 * FloatingPill.PREVIEW_PAD
        self.assertAlmostEqual(self.pill.preview_scroll_target(), text_h - inner, delta=1)
        QTest.qWait(320)  # smooth 220 ms scroll animation
        self.assertAlmostEqual(self.pill._scroll, text_h - inner, delta=1)
        self.pill.grab()  # paints clipped text + top fade without errors

    def test_short_text_does_not_scroll(self):
        self.pill.set_preview_text("theek hai")
        self.assertEqual(self.pill.preview_scroll_target(), 0.0)

    def test_hint_text_is_flagged(self):
        self.pill.set_preview_text(ctl.PREVIEW_NO_MODEL, True)
        self.assertTrue(self.pill._preview_hint)

    def test_capsule_stays_compact_at_the_bottom(self):
        self.pill.set_preview_text(LONG_TEXT)
        pill_rect = self.pill._pill_rect()
        self.assertEqual((pill_rect.width(), pill_rect.height()), (FloatingPill.PILL_W, FloatingPill.PILL_H))
        self.assertEqual(pill_rect.bottom(), self.pill.height())
        self.assertFalse(self.pill.mask().isEmpty(), "transparent gaps pass clicks through")

    def test_preview_never_steals_focus(self):
        self.assertTrue(self.pill.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        self.assertTrue(self.pill.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating))
        if sys.platform == "win32":
            from ctypes import wintypes

            msg = wintypes.MSG()
            msg.message = WM_MOUSEACTIVATE
            handled, result = self.pill.nativeEvent(b"windows_generic_MSG", ctypes.addressof(msg))
            self.assertEqual((handled, result), (True, MA_NOACTIVATE))


class TestWave(unittest.TestCase):
    def test_soft_speech_fills_the_bars(self):
        pill = FloatingPill()
        for _ in range(30):
            pill.set_levels([0.30, 0.38, 0.42, 0.35] * 4)
        mean = sum(pill.display_level(i) for i in range(16)) / 16
        self.assertGreater(mean, 0.7, "quiet speech must not look like flat dashes")
        pill.close()

    def test_silence_rests_at_idle_floor(self):
        pill = FloatingPill()
        for _ in range(60):
            pill.set_levels([0.0] * 16)
        self.assertAlmostEqual(pill.display_level(5), 0.08, delta=0.01)
        pill.close()

    def test_loud_burst_then_soft_recovers_gain(self):
        pill = FloatingPill()
        for _ in range(10):
            pill.set_levels([1.0] * 16)
        for _ in range(240):  # ~4 s of soft speech
            pill.set_levels([0.4] * 16)
        self.assertGreater(pill.display_level(8), 0.9)
        pill.close()


class TestMotion(unittest.TestCase):
    def test_enter_rises_and_fades_in_then_exit_fades_out(self):
        pill = FloatingPill()
        pill.set_state("recording", "Listening", "")
        target = pill._target_pos()
        self.assertEqual(pill.pos().y(), target.y() + FloatingPill.SLIDE_PX, "starts 8 px low")
        QTest.qWait(320)
        self.assertAlmostEqual(pill.windowOpacity(), 1.0, delta=0.01)
        self.assertEqual(pill.pos(), target)
        pill.set_state("hidden")
        QTest.qWait(260)
        self.assertFalse(pill.isVisible())

    def test_state_change_while_shown_does_not_reflash(self):
        pill = FloatingPill()
        pill.set_state("recording", "Listening", "")
        QTest.qWait(320)
        pill.set_state("processing", "Transcribing", "")
        self.assertAlmostEqual(pill.windowOpacity(), 1.0, delta=0.01)
        pill.set_state("done", "Pasted", "3 words")
        self.assertAlmostEqual(pill.windowOpacity(), 1.0, delta=0.01)
        pill.hide()


class FakeRecorder:
    sample_rate = 16000

    def __init__(self, seconds: float):
        rng = np.random.default_rng(3)
        self.audio = (rng.standard_normal(int(16000 * seconds)) * 3000).astype(np.int16)
        self.audio[16000 * 6:16000 * 6 + 1600] = 0  # a pause at 6 s
        self.sent = 0
        self.is_recording = True

    def samples_since(self, _cursor: int):
        self.sent = min(self.audio.size, self.sent + 16000 * 2)  # 2 s of new audio per tick
        if self.sent >= self.audio.size:
            self.is_recording = False
        return self.audio[: self.sent].copy(), 0


class TestLivePreviewWorker(unittest.TestCase):
    def _controller(self, model_dir: str):
        c = SimpleNamespace()
        c.db = MagicMock()
        c.db.get_all_settings.return_value = {"parakeet_model_dir": model_dir}
        c.transcriber = MagicMock()
        c.transcriber.model_loaded = True
        c.transcriber.transcribe_samples.side_effect = lambda w, r, s: f"[{len(w) / r:.1f}s]"
        c.emitted = []
        c._on_preview_text = lambda text, hint=False: c.emitted.append((text, hint))
        c._emit_preview = lambda text, hint=False: ctl.CadenceController._emit_preview(c, text, hint)
        return c

    def test_streams_updates_and_commits_long_audio(self):
        c = self._controller("C:/models/parakeet")
        c.recorder = FakeRecorder(14.0)
        with patch.object(ctl, "PREVIEW_INTERVAL", 0.01), patch.object(ctl, "downloaded_models", return_value=[1]):
            ctl.CadenceController._run_live_preview(c, threading.Event())
        texts = [t for t, hint in c.emitted if not hint]
        self.assertGreaterEqual(len(texts), 3, "preview updates repeatedly while speaking")
        self.assertNotEqual(texts[0], texts[-1])
        # After 8 s the first part is committed at the 6 s pause, so later passes stay short.
        longest = max(call.args[0].size for call in c.transcriber.transcribe_samples.call_args_list)
        self.assertLessEqual(longest, 16000 * 8.5)
        self.assertTrue(any("[6.0s]" in t or "[6.1s]" in t for t in texts), texts)

    def test_no_local_model_shows_a_hint_instead_of_listening_forever(self):
        c = self._controller("")
        c.recorder = FakeRecorder(2.0)
        ctl.CadenceController._run_live_preview(c, threading.Event())
        self.assertEqual(c.emitted, [(ctl.PREVIEW_NO_MODEL, True)])

    def test_quietest_cut_finds_the_pause(self):
        audio = FakeRecorder(9.0).audio
        cut = ctl.quietest_cut(audio, 16000, 5.0, 8.0)
        self.assertTrue(16000 * 6 <= cut <= 16000 * 6 + 1600, cut)


if __name__ == "__main__":
    unittest.main()
