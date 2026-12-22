"""Root-cause polish regression tests: fonts, dark icons, dialogs, models, audio pipeline."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtGui import QColor, QFontDatabase, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

_app = QApplication.instance() or QApplication([])

from cadence.config import THEME, ThemeMode, set_theme_mode
from cadence.core.audio import CHUNK_SECONDS, normalize_gain
from cadence.core.controller import CadenceController, join_chunk_transcripts
from cadence.core.hotkeys import GlobalHotkeyManager
from cadence.core.models import MODEL_REGISTRY
from cadence.core.sounds import SAMPLE_RATE, VOLUME, _sine_envelope_tone, wav_bytes
from cadence.core.transcriber import Transcriber, normalize_waveform
from cadence.ui.icons import IconName, IconWidget, theme_icon_ink
from cadence.ui.theme import build_stylesheet
from cadence.ui.widgets import parse_srt_terms

FONTS_DIR = Path(__file__).resolve().parents[1] / "cadence" / "assets" / "fonts"


class TestSatoshiFont(unittest.TestCase):
    def test_fonts_are_valid_binaries_and_register_as_satoshi(self) -> None:
        styles = ("Regular", "Medium", "Bold", "Black")
        for style in styles:
            path = FONTS_DIR / f"Satoshi-{style}.ttf"
            self.assertTrue(path.is_file(), f"missing {path.name}")
            data = path.read_bytes()
            self.assertGreater(len(data), 10_000)
            self.assertEqual(data[:4], b"\x00\x01\x00\x00", f"{path.name} is not a font binary")
            font_id = QFontDatabase.addApplicationFont(str(path))
            self.assertGreaterEqual(font_id, 0, f"Qt failed to register {path.name}")
            families = QFontDatabase.applicationFontFamilies(font_id)
            self.assertTrue(families)
            self.assertEqual(families[0], "Satoshi")

    def test_qss_uses_satoshi_and_zero_tracking_on_body(self) -> None:
        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            qss = build_stylesheet(mode)
            self.assertIn('"Satoshi"', qss)
            body = qss.split("QLabel#FeedBody {", 1)[1].split("}", 1)[0]
            self.assertIn("letter-spacing: 0px", body)


class TestDarkDialogsAndIcons(unittest.TestCase):
    def test_messagebox_qss_is_high_contrast_in_both_themes(self) -> None:
        for mode, ink in (
            (ThemeMode.WARM_CREAM, "#1C1A17"),
            (ThemeMode.WARM_ESPRESSO, "#F4F4F5"),
        ):
            qss = build_stylesheet(mode)
            self.assertIn("QMessageBox {", qss)
            self.assertIn("QMessageBox QLabel {", qss)
            self.assertIn("QMessageBox QPushButton {", qss)
            block = qss.split("QMessageBox QLabel {", 1)[1].split("}", 1)[0]
            self.assertIn(ink, block)
            button_block = qss.split("QMessageBox QPushButton {", 1)[1].split("}", 1)[0]
            self.assertIn(ink, button_block)

    def test_dark_mode_icons_render_in_light_ink(self) -> None:
        set_theme_mode(ThemeMode.WARM_ESPRESSO)
        try:
            self.assertEqual(theme_icon_ink(), "#F4F4F5")
            widget = IconWidget(IconName.HOME, 24, theme_icon_ink)
            widget.refresh_theme()
            QTest.qWait(20)
            pixmap: QPixmap = widget._cached_pixmap
            self.assertFalse(pixmap.isNull())
            target = QColor("#F4F4F5").rgb()
            found = any(
                pixmap.toImage().pixelColor(x, y).rgb() == target
                for x in range(0, pixmap.width(), 2)
                for y in range(0, pixmap.height(), 2)
            )
            self.assertTrue(found, "dark icon was not tinted #F4F4F5")
        finally:
            set_theme_mode(ThemeMode.WARM_CREAM)


class TestModelDeletion(unittest.TestCase):
    def test_last_model_can_be_deleted_and_active_setting_cleared(self) -> None:
        import tempfile as _tempfile

        from cadence.core.database import Database
        from cadence.ui.main_window import MainWindow

        spec = MODEL_REGISTRY["parakeet_v3"]
        with _tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            db.set_setting("asr_model_id", spec.id)
            window = MainWindow(
                db,
                on_retry=lambda x: None,
                on_history_changed=lambda: None,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
            )
            with (
                patch("cadence.ui.main_window.downloaded_models", return_value=[spec]),
                patch("cadence.ui.main_window.delete_model", return_value=(True, "removed")),
                patch(
                    "cadence.ui.main_window.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Yes,
                ),
                patch.object(window, "_refresh_models"),
            ):
                window._delete_model(spec)
            self.assertEqual(db.get_all_settings().get("asr_model_id", ""), "")
            window.close()


class TestLatencyHelpers(unittest.TestCase):
    def test_background_chunk_join_preserves_order(self) -> None:
        self.assertEqual(join_chunk_transcripts({2: "third", 0: "first", 1: "second"}, "tail"),
                         "first second third tail")
        self.assertEqual(join_chunk_transcripts({}, ""), "")
        self.assertEqual(CHUNK_SECONDS, 20.0)

    def test_chunk_cuts_at_a_pause_not_mid_word(self) -> None:
        """A chunk must not be dispatched while the mic is mid-speech at exactly 20s."""
        from cadence.core.audio import AudioRecorder, TARGET_RATE
        from cadence.core.dsp import StreamResampler

        chunks: list[tuple[int, int]] = []  # (sample count, index)
        recorder = AudioRecorder(on_chunk=lambda samples, index: chunks.append((samples.size, index)))
        recorder._recording = True
        recorder._resampler = StreamResampler(TARGET_RATE, TARGET_RATE)
        recorder._started_at = time.monotonic() - 15.1  # already past CHUNK_AFTER_SECONDS

        block = int(TARGET_RATE * 0.02)  # 20 ms, matching the real callback's block size
        loud = (np.ones((block, 1), dtype=np.int16) * 5000)
        quiet = np.zeros((block, 1), dtype=np.int16)

        # Reach past the old fixed 20s cut point while still talking: must not cut mid-word.
        for _ in range(int(TARGET_RATE * 20.5 / block)):
            recorder._audio_callback(loud, block, None, None)
        self.assertEqual(chunks, [])

        # A single quiet block (e.g. a stop-consonant closure, like the "p" inside "API") is
        # NOT a real pause — must not cut on it alone.
        recorder._audio_callback(quiet, block, None, None)
        self.assertEqual(chunks, [])

        # CHUNK_QUIET_BLOCKS consecutive quiet blocks IS a real pause: now it is safe to cut.
        from cadence.core.audio import CHUNK_QUIET_BLOCKS

        for _ in range(CHUNK_QUIET_BLOCKS - 1):
            recorder._audio_callback(quiet, block, None, None)
        self.assertEqual(len(chunks), 1)
        self.assertGreater(chunks[0][0], int(TARGET_RATE * CHUNK_SECONDS))  # cut later than the old fixed point

    def test_chunk_does_not_cut_on_a_short_quiet_run_mid_speech(self) -> None:
        """A brief gap (well under CHUNK_QUIET_BLOCKS) surrounded by continued speech must not
        be mistaken for a real pause — this is the exact bug behind the "API. API" duplication:
        a short gap inside a word (e.g. around its stop-consonant) is not a sentence pause."""
        from cadence.core.audio import CHUNK_QUIET_BLOCKS, AudioRecorder, TARGET_RATE
        from cadence.core.dsp import StreamResampler

        chunks: list[int] = []
        recorder = AudioRecorder(on_chunk=lambda samples, index: chunks.append(samples.size))
        recorder._recording = True
        recorder._resampler = StreamResampler(TARGET_RATE, TARGET_RATE)
        recorder._started_at = time.monotonic() - 15.1

        block = int(TARGET_RATE * 0.02)
        loud = (np.ones((block, 1), dtype=np.int16) * 5000)
        quiet = np.zeros((block, 1), dtype=np.int16)
        short_gap = max(1, CHUNK_QUIET_BLOCKS - 3)  # well short of a real pause

        for _ in range(int(TARGET_RATE * 20.5 / block)):
            recorder._audio_callback(loud, block, None, None)
        for _ in range(short_gap):
            recorder._audio_callback(quiet, block, None, None)
        recorder._audio_callback(loud, block, None, None)  # speech resumes: the gap was not a pause
        self.assertEqual(chunks, [])

    def test_chunk_force_cuts_a_long_run_with_no_pause(self) -> None:
        """Continuous speech with zero pauses must still be cut, so one sentence can't grow forever."""
        from cadence.core.audio import CHUNK_MAX_SECONDS, AudioRecorder, TARGET_RATE
        from cadence.core.dsp import StreamResampler

        chunks: list[int] = []
        recorder = AudioRecorder(on_chunk=lambda samples, index: chunks.append(samples.size))
        recorder._recording = True
        recorder._resampler = StreamResampler(TARGET_RATE, TARGET_RATE)
        recorder._started_at = time.monotonic() - 15.1

        block = int(TARGET_RATE * 0.02)
        loud = (np.ones((block, 1), dtype=np.int16) * 5000)
        for _ in range(int(TARGET_RATE * (CHUNK_MAX_SECONDS + 2) / block)):
            recorder._audio_callback(loud, block, None, None)
        self.assertEqual(len(chunks), 1)
        self.assertLessEqual(chunks[0], int(TARGET_RATE * CHUNK_MAX_SECONDS) + block)

    def test_in_memory_waveform_normalization(self) -> None:
        wave = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        normalized = normalize_waveform(wave)
        self.assertEqual(normalized.dtype, np.float32)
        self.assertAlmostEqual(float(np.max(np.abs(normalized))), 0.75, places=5)

    def test_transcribe_samples_passes_ndarray_to_onnx_asr(self) -> None:
        fake_model = MagicMock()
        fake_model.recognize.return_value = "hello from ram"
        fake_module = MagicMock()
        fake_module.load_model.return_value = fake_model
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "encoder-model.int8.onnx").write_bytes(b"x" * 128)
            settings = {
                "asr_provider": "parakeet_onnx",
                "parakeet_model_name": "nemo-parakeet-tdt-0.6b-v3",
                "parakeet_model_dir": tmp,
            }
            transcriber = Transcriber()
            with patch.dict(sys.modules, {"onnx_asr": fake_module}):
                # 0.5 s clip: above the 0.25 s minimum for a single-word utterance.
                text = transcriber.transcribe_samples(
                    (np.sin(np.arange(8000) * 0.05) * 0.2).astype(np.float32), 16000, settings
                )
            self.assertEqual(text, "hello from ram")
            args = fake_model.recognize.call_args
            self.assertIsInstance(args.args[0], np.ndarray)
            self.assertEqual(args.kwargs.get("sample_rate"), 16000)


class TestHotkeyDebounce(unittest.TestCase):
    def test_toggle_fires_once_per_physical_press(self) -> None:
        on_toggle = MagicMock()
        manager = GlobalHotkeyManager(
            on_hold_start=MagicMock(),
            on_hold_stop=MagicMock(),
            on_toggle=on_toggle,
            on_cancel=MagicMock(),
            on_copy_last=MagicMock(),
            on_open_app=MagicMock(),
            is_recording_fn=lambda: False,
        )
        manager.update_bindings({"toggle": "ctrl+2"})
        down = lambda vk: manager._handle_key_event(vk, is_down=True, is_up=False)
        up = lambda vk: manager._handle_key_event(vk, is_down=False, is_up=True)

        down(0x11)  # ctrl
        down(0x32)  # 2
        down(0x32)  # OS key-repeat
        up(0x32)
        up(0x11)
        QTest.qWait(60)
        self.assertEqual(on_toggle.call_count, 1)

        # Second physical tap after the debounce window fires again
        time.sleep(0.17)
        down(0x11)
        down(0x32)
        up(0x32)
        up(0x11)
        QTest.qWait(60)
        self.assertEqual(on_toggle.call_count, 2)


class TestSounds(unittest.TestCase):
    def test_wav_bytes_are_44100_hz_16bit_with_045_peak(self) -> None:
        tone = _sine_envelope_tone(520, 680, 140)
        self.assertLessEqual(float(np.max(np.abs(tone))), VOLUME + 1e-6)
        data = wav_bytes(tone)
        self.assertTrue(data.startswith(b"RIFF"))
        with wave.open(io.BytesIO(data), "rb") as wf:
            self.assertEqual(wf.getframerate(), SAMPLE_RATE)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getnchannels(), 1)
        self.assertAlmostEqual(VOLUME, 0.68)


class TestSrtImport(unittest.TestCase):
    def test_srt_timecodes_and_numbers_are_stripped(self) -> None:
        srt = (
            "1\n00:00:01,000 --> 00:00:02,500\n<i>Hello Parakeet</i>\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nCodex again\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.srt"
            path.write_text(srt, encoding="utf-8")
            words = parse_srt_terms(path, extract_words=True)
            self.assertIn("Hello", words)
            self.assertIn("Parakeet", words)
            self.assertIn("Codex", words)
            self.assertNotIn("1", words)
            self.assertFalse(any("-->" in w for w in words))
            lines = parse_srt_terms(path, extract_words=False)
            self.assertEqual(lines, ["Hello Parakeet", "Codex again"])


if __name__ == "__main__":
    unittest.main()
