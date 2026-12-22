"""Round 3: Whisper hallucination guard, combo chevrons, Copy glyph, 3-line preview cap, pill drag."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtGui import QImage, QColor
from PySide6.QtWidgets import QApplication

from cadence.core import audio
from cadence.core.transcriber import (
    PHANTOM_PHRASES,
    Transcriber,
    _clip_is_quiet,
    strip_phantom_phrases,
    text_from_verbose,
)
from cadence.ui.pill import FloatingPill
from cadence.ui.widgets import FeedIconButton, StyledComboBox

_APP = QApplication.instance() or QApplication([])


class TestWhisperGuard(unittest.TestCase):
    def test_low_no_speech_segments_are_dropped(self):
        payload = {"segments": [
            {"text": " Send the invoice today.", "no_speech_prob": 0.05, "avg_logprob": -0.2},
            {"text": " Thank you for watching.", "no_speech_prob": 0.9, "avg_logprob": -1.4},
        ]}
        self.assertEqual(text_from_verbose(payload), "Send the invoice today.")

    def test_low_confidence_segment_is_dropped(self):
        payload = {"segments": [
            {"text": "real words", "no_speech_prob": 0.1, "avg_logprob": -0.3},
            {"text": "guessed words", "no_speech_prob": 0.1, "avg_logprob": -1.6},
        ]}
        self.assertEqual(text_from_verbose(payload), "real words")

    def test_plain_text_response_still_works(self):
        self.assertEqual(text_from_verbose({"text": "theek hai"}), "theek hai")

    def test_outro_phrase_removed_when_it_is_the_whole_output(self):
        for phrase in PHANTOM_PHRASES:
            self.assertEqual(strip_phantom_phrases(phrase.capitalize() + "."), "", phrase)

    def test_outro_tail_removed_only_on_quiet_clips(self):
        self.assertEqual(
            strip_phantom_phrases("Send the report today. Thank you for watching.", tail_only_quiet=True),
            "Send the report today",
        )
        self.assertEqual(
            strip_phantom_phrases("Send the report today. Thank you for watching.", tail_only_quiet=False),
            "Send the report today. Thank you for watching.",
        )

    def test_real_speech_containing_the_phrase_is_kept(self):
        text = "I said thank you for watching the demo closely."
        self.assertEqual(strip_phantom_phrases(text, tail_only_quiet=True), text)

    def test_quiet_clip_detector(self):
        with tempfile.TemporaryDirectory() as tmp:
            quiet = Path(tmp) / "q.wav"
            loud = Path(tmp) / "l.wav"
            audio.save_pcm16_wav(quiet, (np.random.default_rng(0).standard_normal(16000) * 10).astype(np.int16))
            audio.save_pcm16_wav(loud, (np.sin(np.arange(16000) * 0.1) * 12000).astype(np.int16))
            self.assertTrue(_clip_is_quiet(quiet))
            self.assertFalse(_clip_is_quiet(loud))

    def test_groq_request_uses_verbose_json_and_numeric_zero_temperature(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            audio.save_pcm16_wav(wav, (np.sin(np.arange(16000) * 0.1) * 9000).astype(np.int16))
            resp = MagicMock()
            resp.json.return_value = {"segments": [{"text": "ok", "no_speech_prob": 0, "avg_logprob": -0.1}]}
            with patch("cadence.core.transcriber.httpx.Client.post", return_value=resp) as post:
                Transcriber()._transcribe_http(wav, url="https://x", model="whisper-large-v3", api_key="k")
            data = post.call_args.kwargs["data"]
            self.assertEqual(data["response_format"], "verbose_json")
            self.assertEqual(data["temperature"], 0.0)


class TestComboChevron(unittest.TestCase):
    def test_styled_combo_paints_a_visible_chevron(self):
        combo = StyledComboBox()
        combo.addItems(["one", "two"])
        combo.resize(260, 40)
        combo.show()
        _APP.processEvents()
        img = QImage(combo.size(), QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor("#FFFFFF"))
        combo.render(img)
        # Sample the arrow region on the right: at least one dark stroke pixel must exist
        dark = sum(
            1 for x in range(combo.width() - 30, combo.width() - 6)
            for y in range(combo.height() // 2 - 6, combo.height() // 2 + 6)
            if img.pixelColor(x, y).lightness() < 140
        )
        self.assertGreater(dark, 6, "chevron must be visibly painted")
        combo.close()

    def test_theme_popup_has_no_default_blue_selection(self):
        from cadence.config import ThemeMode
        from cadence.ui.theme import build_stylesheet

        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            qss = build_stylesheet(mode)
            self.assertIn("QComboBox QAbstractItemView::item:selected", qss)
            self.assertNotIn("#0078D7", qss.upper())  # Windows accent blue
            # Only real selection rules count; words inside comments do not.
            code = "\n".join(line for line in qss.splitlines() if not line.strip().startswith("/*"))
            self.assertNotIn("alternate-background-color", code)
            self.assertNotIn("selection-background-color: #0078", code.lower())


class TestCopyGlyph(unittest.TestCase):
    def _render(self, kind: str, hover: bool) -> QImage:
        btn = FeedIconButton(kind)
        btn.resize(28, 28)
        img = QImage(28, 28, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor("#FFFFFF"))
        btn._hover_for_test = hover
        btn.render(img)
        return img

    def test_copy_glyph_is_drawn_and_stays_inside_the_button(self):
        img = self._render("copy", hover=False)
        ink = [
            (x, y) for x in range(28) for y in range(28)
            if img.pixelColor(x, y).lightness() < 170
        ]
        self.assertGreater(len(ink), 20, "copy glyph must be drawn")
        self.assertTrue(all(2 <= x <= 25 and 2 <= y <= 25 for x, y in ink), "glyph stays inside the hit area")

    def test_glyph_sizes_match_across_play_stop_copy_more(self):
        for kind in ("play", "stop", "copy", "more"):
            img = self._render(kind, hover=False)
            xs = [x for x in range(28) for y in range(28) if img.pixelColor(x, y).lightness() < 170]
            ys = [y for x in range(28) for y in range(28) if img.pixelColor(x, y).lightness() < 170]
            self.assertTrue(xs and ys, kind)
            self.assertLessEqual(max(xs) - min(xs), 19, f"{kind} glyph too wide")
            self.assertLessEqual(max(ys) - min(ys), 19, f"{kind} glyph too tall")


class TestPreviewThreeLineCap(unittest.TestCase):
    def test_default_is_two_lines_and_never_taller_than_three(self):
        pill = FloatingPill()
        pill.set_pill_mode("live_preview")
        pill.set_state("recording", "Listening", "")
        self.assertEqual(pill._preview_h, pill.preview_box_height(2))
        long_text = " ".join(["word"] * 400)
        pill.set_preview_text(long_text)
        self.assertLessEqual(pill._preview_h, pill.preview_max_height())
        self.assertEqual(pill.preview_max_height(), pill.preview_box_height(3))
        pill.hide()


class TestDraggablePill(unittest.TestCase):
    def setUp(self):
        self.pill = FloatingPill()
        self.addCleanup(self.pill.close)

    def test_saved_offset_is_applied_and_clamped(self):
        geo = _APP.primaryScreen().availableGeometry()
        self.pill.set_saved_offset((60, 45))
        target = self.pill._target_pos()
        self.assertEqual((target.x() - geo.x(), target.y() - geo.y()), (60, 45))
        self.pill.set_saved_offset((10_000, 10_000))
        far = self.pill._target_pos()
        self.assertLessEqual(far.x() + self.pill.width(), geo.right() + 1)
        self.assertLessEqual(far.y() + self.pill.height(), geo.bottom() + 1)

    def test_reset_returns_to_bottom_center(self):
        self.pill.set_saved_offset((5, 5))
        self.pill.reset_position()
        self.assertIsNone(self.pill.saved_offset())
        geo = _APP.primaryScreen().availableGeometry()
        center = self.pill._target_pos()
        self.assertEqual(center.x(), geo.x() + (geo.width() - self.pill.width()) // 2)

    def test_drag_zone_excludes_cancel_and_confirm_buttons(self):
        self.pill.set_pill_mode("dynamic")
        self.pill.set_state("recording", "Listening", "")
        self.pill.show()
        _APP.processEvents()
        cancel_center = self.pill._cancel_btn.geometry().center()
        finish_center = self.pill._finish_btn.geometry().center()
        self.assertFalse(self.pill._drag_zone(cancel_center))
        self.assertFalse(self.pill._drag_zone(finish_center))
        self.assertTrue(self.pill._drag_zone(QPoint(self.pill.width() // 2, self.pill.height() // 2)))

    def test_drag_position_is_saved_through_signal(self):
        received = []
        self.pill.position_dragged.connect(lambda off: received.append(off))
        self.pill._saved_offset = None
        self.pill.set_state("recording", "Listening", "")
        self.pill.show()
        _APP.processEvents()
        self.pill._saved_offset = (30, 20)
        self.pill.position_dragged.emit((30, 20))
        self.assertEqual(received, [(30, 20)])


if __name__ == "__main__":
    unittest.main()
