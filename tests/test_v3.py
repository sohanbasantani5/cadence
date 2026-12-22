"""Cadence v3: espresso pill redesign, massive brain, NVIDIA NIM chain, Meetings."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QPushButton

_app = QApplication.instance() or QApplication([])

from cadence.config import ThemeMode, set_theme_mode
from cadence.core import meeting_recorder as mr_mod
from cadence.core.cleaner import (
    NVIDIA_BASE_URL,
    NVIDIA_DEFAULT_MODEL,
    NVIDIA_FALLBACK_MODEL,
    TranscriptCleaner,
    apply_phonetic_repairs,
    build_providers,
)
from cadence.core.database import Database, starter_corrections, starter_terms
from cadence.core.meeting_notes import (
    OVERVIEW_SECTIONS,
    extractive_overview,
    generate_overview,
    meeting_to_markdown,
    stitch_transcripts,
    transcribe_meeting,
)
from cadence.core.meeting_recorder import MeetingRecorder
from cadence.ui.main_window import MainWindow
from cadence.ui.pill import FloatingPill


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


class TestEspressoPill(unittest.TestCase):
    def setUp(self) -> None:
        set_theme_mode(ThemeMode.WARM_CREAM)
        self.pill = FloatingPill()

    def tearDown(self) -> None:
        self.pill.hide(); self.pill.deleteLater(); _pump()

    def test_compact_geometry_and_bars(self) -> None:
        self.assertEqual((FloatingPill.PILL_W, FloatingPill.PILL_H), (126, 32))
        self.assertEqual(FloatingPill.PILL_RADIUS, 16)
        self.assertEqual((FloatingPill.PROC_W, FloatingPill.PROC_H), (96, 32))
        self.assertEqual(FloatingPill.WAVE_BARS, 11)
        self.assertEqual(FloatingPill.BAR_W, 2.0)
        self.assertEqual(FloatingPill.BAR_GAP, 3.0)
        self.assertEqual(FloatingPill.PREVIEW_W, 340)
        self.pill.set_state("recording", "Listening", "")
        _pump()
        self.assertEqual(self.pill._pill_rect().width(), 126)
        self.assertEqual(self.pill._pill_rect().height(), 32)
        self.assertFalse(self.pill._cancel_btn.isHidden())
        self.pill.set_state("processing", "Transcribing", "")
        _pump()
        self.assertEqual(self.pill._pill_rect().width(), 96)
        self.assertEqual(self.pill._pill_rect().height(), 32)
        self.assertTrue(self.pill._cancel_btn.isHidden())
        self.assertTrue(self.pill._finish_btn.isHidden())
        before = self.pill._spin_frame
        self.pill._tick_animation()
        self.pill._spin_acc = 90
        self.pill._tick_animation()
        self.assertNotEqual(self.pill._spin_frame, before)

    def test_bold_circular_chips(self) -> None:
        self.pill.set_state("recording", "Listening", "")
        self.pill.show(); _pump()
        cancel, confirm = self.pill._cancel_btn, self.pill._finish_btn
        self.assertEqual((cancel.width(), cancel.height()), (22, 22))
        self.assertEqual((confirm.width(), confirm.height()), (22, 22))
        self.assertEqual(cancel.chip_color(), QColor("#38332E"))
        self.assertEqual(confirm.chip_color(), QColor("#FAF8F5"))
        self.assertEqual(cancel.glyph_color(), QColor("#FAF8F5"))
        self.assertEqual(confirm.glyph_color(), QColor("#141210"))
        # 5px inset from capsule edges
        rect = self.pill._pill_rect()
        self.assertEqual(cancel.geometry().x(), int(rect.left()) + 5)
        self.assertAlmostEqual(confirm.geometry().right(), int(rect.right()) - 5, delta=1)
        cancel.set_hover(True)
        self.assertEqual(cancel.chip_color(), QColor("#523A36"))

    def test_chip_clicks_and_indigo_wave(self) -> None:
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent

        hits = []
        self.pill.cancel_clicked.connect(lambda: hits.append("cancel"))
        self.pill.finish_clicked.connect(lambda: hits.append("finish"))
        self.pill.set_state("recording", "Listening", "")
        self.pill.show(); _pump()
        for name, btn in (("cancel", self.pill._cancel_btn), ("finish", self.pill._finish_btn)):
            center = btn.mapTo(self.pill, btn.rect().center())
            ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(center), Qt.MouseButton.LeftButton,
                             Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(self.pill, ev)
            self.assertEqual(self.pill.chip_at(QPointF(center)), name)
        self.assertEqual(hits, ["cancel", "finish"])
        from cadence.ui.pill import _wave_color
        mid = _wave_color(5, 11)
        self.assertEqual((mid.red(), mid.green(), mid.blue()), (0x63, 0x66, 0xF1))

    def test_cancelled_undo_pill(self) -> None:
        undone = []
        self.pill.undo_clicked.connect(lambda: undone.append(1))
        self.pill.set_state("cancelled", "Transcript cancelled", "")
        _pump()
        self.assertTrue(self.pill._undo_btn.isVisible())
        self.assertGreater(self.pill.cancel_fraction_left(), 0.9)
        self.pill._undo_btn.click()
        self.assertEqual(undone, [1])

    def test_capsule_center_does_not_shift(self) -> None:
        self.pill.move(400, 300)
        self.pill.set_state("recording", "Listening", "")
        _pump()
        centers = [self.pill.capsule_center_x()]
        for state in ("processing", "cancelled"):
            self.pill.set_state(state, "", "")
            _pump()
            centers.append(self.pill.capsule_center_x())
        self.assertLessEqual(max(centers) - min(centers), 1)
        self.assertEqual(self.pill._pill_rect().width(), 248)

    def test_wave_envelope_center_taller_than_edges(self) -> None:
        self.pill.set_levels([1.0] * 16)
        _pump()
        centre = self.pill.wave_bar_level(5)
        edge = self.pill.wave_bar_level(0)
        self.assertGreater(centre, edge)
        self.pill.set_levels([0.0] * 16)
        _pump()

    def test_recording_capsule_is_dark_espresso_pixel(self) -> None:
        self.pill.set_pill_mode("live_preview")
        self.pill.set_state("recording", "Listening", "")
        self.pill.set_preview_text("hello preview")
        self.pill.show(); _pump()
        img = self.pill.grab().toImage()
        rect = self.pill._pill_rect()
        # Inside the capsule but away from buttons/wave: espresso fill
        px = img.pixelColor(int(rect.left()) + 36, int(rect.center().y()))
        self.assertEqual((px.red(), px.green(), px.blue()), (0x14, 0x12, 0x10))


class TestMassiveBrain(unittest.TestCase):
    def test_2000_plus_unique_terms_under_150kb(self) -> None:
        path = Path(__file__).resolve().parents[1] / "cadence/data/starter_dictionary.json"
        self.assertLess(path.stat().st_size, 150 * 1024)
        data = json.loads(path.read_text(encoding="utf-8"))
        all_terms = [t for group in data["terms"].values() for t in group]
        self.assertGreaterEqual(len(all_terms), 2000)
        self.assertEqual(len({t.lower() for t in all_terms}), len(all_terms))  # zero duplicates
        self.assertGreaterEqual(len(data["terms"]["hinglish_and_phrases"]), 250)
        for expected in ("Claude Code", "NVIDIA NIM", "Parakeet", "Y Combinator", "Udyam",
                         "Figma", "ElevenLabs", "MacBook", "ChatGPT", "OpenRouter", "theek hai"):
            self.assertIn(expected, all_terms)

    def test_100_plus_phonetic_corrections_applied_cleanly(self) -> None:
        corr = starter_corrections()
        self.assertGreaterEqual(len(corr), 100)
        out = apply_phonetic_repairs("I use Wysper and Chat GPT with Grog API and Parakit daily", corr)
        self.assertIn("Wispr Flow", out)
        self.assertIn("ChatGPT", out)
        self.assertIn("Groq API", out)
        self.assertIn("Parakeet", out)
        # Word-boundary safety: substrings inside other words are untouched
        self.assertEqual(apply_phonetic_repairs("Groggy mornings", corr), "Groggy mornings")

    def test_brain_search_is_fast(self) -> None:
        terms = starter_terms()
        self.assertGreaterEqual(len(terms), 2000)
        start = time.perf_counter()
        for q in ("nvidia", "parakeet", "worse", "zerodha"):
            [t for t in terms if q in t.lower()]
        self.assertLess(time.perf_counter() - start, 1.0)


class _FakeResp:
    def __init__(self, status: int, content: str = "") -> None:
        self.status_code = status
        self._content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class _FakeClient:
    def __init__(self, statuses: list[int]) -> None:
        self.statuses = list(statuses)
        self.payloads: list[dict] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(dict(json))
        status = self.statuses.pop(0) if self.statuses else 200
        return _FakeResp(status, '{"cleaned_text": "hello world", "new_terms": [], "uncertain_terms": []}')


def _settings(**over):
    s = {
        "llm_enabled": "true", "llm_base_url": "https://api.groq.com/openai/v1",
        "llm_api_key": "dummy-groq", "llm_model": "llama-3.3-70b-versatile",
        "nvidia_api_key": "dummy-nv", "nvidia_model": NVIDIA_DEFAULT_MODEL,
        "openrouter_api_key": "dummy-or", "openrouter_model": "openrouter/free",
        "gemini_api_key": "dummy-gem", "gemini_model": "gemini-2.5-flash",
    }
    s.update(over)
    return s


class TestNvidiaNimChain(unittest.TestCase):
    def test_provider_order_and_blank_skipping(self) -> None:
        providers = build_providers(_settings())
        self.assertEqual([p.name for p in providers], ["groq", "nvidia", "openrouter", "gemini"])
        self.assertEqual(providers[1].base_url, NVIDIA_BASE_URL)
        self.assertEqual(providers[1].model, NVIDIA_DEFAULT_MODEL)
        sparse = build_providers(_settings(nvidia_api_key="", llm_api_key=""))
        self.assertEqual([p.name for p in sparse], ["openrouter", "gemini"])

    def test_nvidia_410_falls_back_to_llama(self) -> None:
        cleaner = TranscriptCleaner()
        cleaner._client = _FakeClient([410, 200])
        from cadence.core.cleaner import Provider

        out = cleaner._complete(Provider("nvidia", NVIDIA_BASE_URL, "k", NVIDIA_DEFAULT_MODEL), "sys", "user", 100)
        self.assertIn("hello world", out)
        self.assertEqual(len(cleaner._client.payloads), 2)
        self.assertEqual(cleaner._client.payloads[0]["model"], NVIDIA_DEFAULT_MODEL)
        self.assertEqual(cleaner._client.payloads[1]["model"], NVIDIA_FALLBACK_MODEL)
        cleaner.close()

    def test_chain_failover_groq_429_to_nvidia(self) -> None:
        cleaner = TranscriptCleaner()

        def fake_complete(provider, system, user, max_tokens, timeout=None):
            if provider.name == "groq":
                raise RuntimeError("429 rate limited")
            return '{"cleaned_text": "via nvidia", "new_terms": [], "uncertain_terms": []}'

        cleaner._complete = fake_complete  # type: ignore[method-assign]
        result = cleaner.clean("raw words here", dictionary_words=[], target_app="", settings=_settings())
        self.assertEqual(result.provider, "nvidia")
        self.assertEqual(result.cleaned_text, "via nvidia")
        cleaner.close()


class TestMeetingRecorder(unittest.TestCase):
    def test_chunks_written_to_local_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = MeetingRecorder(7, meetings_root=Path(tmp), chunk_seconds=0.1)
            with patch.object(mr_mod, "sd", None):
                rec.start()
                self.assertIn("unavailable", rec.status_note)
            rec.feed_pcm(np.ones(16000, dtype=np.int16))
            rec.feed_pcm(np.ones(16000, dtype=np.int16))
            time.sleep(0.05)  # Windows monotonic ticks at ~15.6ms: never assert a sub-tick elapsed
            chunks = rec.stop()
            self.assertGreaterEqual(len(chunks), 2)
            for chunk in chunks:
                self.assertTrue(chunk.path.is_file())
                self.assertIn("7", str(chunk.path))
            self.assertGreater(rec.elapsed_seconds(), 0)
            self.assertRegex(rec.elapsed_text(), r"^\d{2}:\d{2}:\d{2}$")
            self.assertEqual(rec.folder_path, Path(tmp) / "7")

    def test_detect_loopback(self) -> None:
        class FakeSD:
            def query_devices(self, device=None, kind=None):
                return [
                    {"name": "Speakers (Loopback)", "max_input_channels": 2, "hostapi": 0},
                    {"name": "Mic", "max_input_channels": 1, "hostapi": 0},
                ]

            def query_hostapis(self):
                return [{"name": "Windows WASAPI"}]

        with tempfile.TemporaryDirectory() as tmp:
            rec = MeetingRecorder(1, meetings_root=Path(tmp))
            with patch.object(mr_mod, "sd", FakeSD()):
                self.assertEqual(rec.detect_loopback(), 0)
            with patch.object(mr_mod, "sd", None):
                self.assertIsNone(rec.detect_loopback())

    def test_pause_resume_stop_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = MeetingRecorder(2, meetings_root=Path(tmp), chunk_seconds=0.05)
            with patch.object(mr_mod, "sd", None):
                rec.start(); rec.feed_pcm(np.ones(800, dtype=np.int16))
                rec.pause()
                self.assertEqual(rec.state, "paused")
                rec.start()
                self.assertTrue(rec.is_recording)
                rec.stop()
                self.assertEqual(rec.state, "stopped")


class TestMeetingNotes(unittest.TestCase):
    def test_stitch_markers(self) -> None:
        out = stitch_transcripts([(0, "hello there"), (300, "second chunk words")])
        self.assertIn("[00:00] hello there", out)
        self.assertIn("[05:00] second chunk words", out)

    def test_extractive_overview_sections(self) -> None:
        text = "[00:00] We agreed the price is 50000 rupees. Priya will send the invoice by Friday. Revenue grew 20 percent."
        overview = extractive_overview(text)
        for section in OVERVIEW_SECTIONS:
            self.assertIn(f"## {section}", overview)
        self.assertIn("50000", overview)

    def test_generate_overview_via_chain_cleaner(self) -> None:
        class FakeCleaner:
            def _complete(self, provider, system, user, max_tokens, timeout=None):
                return ("## Executive Summary\nShort.\n\n## Key Discussion Points\n- A\n\n"
                        "## Pricing / Numbers / Commitments\n- 42\n\n## Decisions Made\n- Go\n\n## Action Items\n- Email team")

        overview = generate_overview("[00:00] hello world meeting", _settings(), cleaner=FakeCleaner())  # type: ignore[arg-type]
        for section in OVERVIEW_SECTIONS:
            self.assertIn(f"## {section}", overview)

    def test_casual_transcript_is_not_all_none(self) -> None:
        text = "[00:12] We just caught up about the weekend. Then we talked about coffee and heading home."

        class BlankCleaner:
            def _complete(self, provider, system, user, max_tokens, timeout=None):
                return "\n\n".join(f"## {s}\n- None mentioned." for s in OVERVIEW_SECTIONS)

        overview = generate_overview(text, _settings(), cleaner=BlankCleaner())  # type: ignore[arg-type]
        self.assertIn("weekend", overview)
        self.assertNotIn("## Executive Summary\n- None mentioned.", overview)

    def test_llm_failure_names_the_reason(self) -> None:
        class Boom:
            def _complete(self, provider, system, user, max_tokens, timeout=None):
                raise RuntimeError("HTTP 401")

        overview = generate_overview("We talked about the launch.", _settings(), cleaner=Boom())  # type: ignore[arg-type]
        self.assertIn("Summary unavailable:", overview)
        self.assertIn("401", overview)
        self.assertIn("launch", overview)

    def test_silence_gate_keeps_real_okay(self) -> None:
        from cadence.core.transcriber import drop_quiet_hallucination, waveform_is_quiet

        self.assertTrue(waveform_is_quiet(np.zeros(16000, dtype=np.int16), 16000))
        loud = (np.ones(16000, dtype=np.int16) * 8000)
        self.assertFalse(waveform_is_quiet(loud, 16000))
        self.assertEqual(drop_quiet_hallucination("Mm-hmm.", quiet=True), "")
        self.assertEqual(drop_quiet_hallucination("Okay.", quiet=True), "")
        self.assertEqual(drop_quiet_hallucination("Okay.", quiet=False), "Okay.")
        self.assertIn("thank you", drop_quiet_hallucination("Thank you for the update.", quiet=False).lower())

    def test_cli_command_has_no_period(self) -> None:
        from cadence.core.cleaner import apply_phonetic_repairs, polish_cli
        from cadence.core.database import starter_corrections

        fixed = apply_phonetic_repairs("npm rundeb", starter_corrections())
        self.assertEqual(polish_cli(fixed + "."), "npm run dev")
        self.assertEqual(polish_cli("Please ship the build tomorrow morning now.", "PowerShell"), "Please ship the build tomorrow morning now.")

    def test_whisper_language_modes(self) -> None:
        from cadence.core.transcriber import build_whisper_prompt, whisper_language

        prompt = build_whisper_prompt(["npm run dev"])
        self.assertIn("aaj main kaam nahi karunga", prompt)
        self.assertLessEqual(len(prompt), 480)
        self.assertIsNone(whisper_language({}))
        self.assertIsNone(whisper_language({"asr_language": "auto"}))
        self.assertEqual(whisper_language({"asr_language": "en"}), "en")
        self.assertEqual(whisper_language({"asr_language": "hi"}), "hi")
        self.assertIn("aaj main kaam nahi karunga", __import__("cadence.core.cleaner", fromlist=["SYSTEM_PROMPT"]).SYSTEM_PROMPT)

    def test_meeting_viewer_contrast(self) -> None:
        from cadence.ui.theme import build_stylesheet, meeting_viewer_colors

        def lum(hex_color: str) -> float:
            def ch(c: float) -> float:
                c = c / 255
                return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            h = hex_color.lstrip("#")
            r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
            return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)

        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            bg, fg, _border = meeting_viewer_colors(mode)
            hi, lo = max(lum(bg), lum(fg)), min(lum(bg), lum(fg))
            self.assertGreaterEqual((hi + 0.05) / (lo + 0.05), 7)
            sheet = build_stylesheet(mode)
            self.assertIn(bg, sheet)
            self.assertIn(fg, sheet)

    def test_dictionary_hides_brain_but_keeps_loader(self) -> None:
        from PySide6.QtWidgets import QPushButton

        from cadence.core.database import GENERIC_STARTER_WORDS, load_starter_dictionary

        data = load_starter_dictionary()
        terms = [t for group in data["terms"].values() for t in group]
        self.assertEqual(len(terms), 2322)  # 2069 original + filming_and_editing + indian_names_and_places + ai_models_and_news
        self.assertEqual(len(data["phonetic_corrections"]), 170)
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            try:
                words = {w.word for w in window.db.list_dictionary()}
                self.assertEqual(words, set(GENERIC_STARTER_WORDS))
                self.assertNotIn("Sohan", words)
                self.assertNotIn("Sohan Basantani", words)
                self.assertNotIn("brain", window._dict_tab_buttons)
                self.assertFalse(any("Built-in Brain" in b.text() for b in window.findChildren(QPushButton)))
            finally:
                window.close(); window.deleteLater(); _pump()

    def test_transcribe_meeting_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "3"; folder.mkdir()
            for idx, secs in enumerate((1, 1)):
                with wave.open(str(folder / f"chunk_{idx:03d}.wav"), "wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                    wf.writeframes(np.zeros(16000 * secs, dtype=np.int16).tobytes())

            class FakeTranscriber:
                def transcribe(self, path, settings):
                    return f"words from {path.name}"

            overview, transcript = transcribe_meeting(
                folder, _settings(nvidia_api_key="", openrouter_api_key="", gemini_api_key="", llm_api_key=""),
                transcriber=FakeTranscriber(), chunk_seconds=300,
            )
            self.assertIn("[00:00]", transcript)
            self.assertIn("[05:00]", transcript)
            self.assertIn("words from chunk_001.wav", transcript)
            md = meeting_to_markdown("My Meeting", overview, transcript)
            self.assertIn("# My Meeting", md)
            self.assertIn("## Full Transcript", md)


class _FakeMeetingRecorder:
    def __init__(self, meeting_id, **kw) -> None:
        self.meeting_id = meeting_id
        self.folder_path = Path(kw.get("meetings_root", ".")) / str(meeting_id)
        self.status_note = "Fake recorder"
        self._rec = False

    def start(self) -> None: self._rec = True
    def pause(self) -> None: self._rec = False
    @property
    def is_recording(self) -> bool: return self._rec
    def stop(self) -> list: self._rec = False; return []
    def elapsed_seconds(self) -> float: return 12.0
    def elapsed_text(self) -> str: return "00:00:12"


class TestMeetingsUI(unittest.TestCase):
    def test_meetings_tab_controls_and_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            window.show(); _pump()
            window._switch_page(1); _pump()
            self.assertEqual(window.stack.currentWidget(), window._page_meetings)
            nav_labels = [b.property("index") for b in window._nav_buttons]
            self.assertIn(1, nav_labels)
            with patch("cadence.ui.main_window.MeetingRecorder", _FakeMeetingRecorder):
                window._meeting_title_input.setText("Sprint Planning")
                window._start_meeting(); _pump()
                self.assertIsNotNone(window._meeting_id)
                meeting = window.db.get_meeting(window._meeting_id)
                self.assertEqual(meeting.title, "Sprint Planning")
                self.assertTrue(window._meeting_stop_btn.isEnabled())
                window._stop_meeting()
                # poll until background transcription finalises
                for _ in range(60):
                    _pump()
                    if window._meeting_thread is not None and not window._meeting_thread.is_alive():
                        window._poll_meeting_thread()
                        break
                    time.sleep(0.05)
                done = window.db.get_meeting(window._meeting_id)
                self.assertEqual(done.status, "completed")
            window.close()

    def test_open_meeting_overview_vs_transcript_tabs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            mid = window.db.create_meeting("Sample Sync")
            window.db.update_meeting(mid, status="completed", overview="## Executive Summary\nDone.",
                                      transcript="[00:00] full words here")
            window._open_meeting(mid); _pump()
            self.assertIn("Done.", window._meeting_overview_edit.toPlainText())
            self.assertIn("Executive Summary", window._meeting_overview_edit.toPlainText())
            self.assertNotIn("##", window._meeting_overview_edit.toPlainText())
            self.assertEqual(window._meeting_transcript_edit.toPlainText(), "[00:00] full words here")
            window._switch_meeting_tab(1)
            self.assertEqual(window._meeting_detail_stack.currentIndex(), 1)
            window._delete_selected_meeting(); _pump()
            self.assertIsNone(window._selected_meeting())
            window.close(); window.deleteLater(); _pump()

    def test_regenerate_summary_is_off_ui_thread(self) -> None:
        import threading
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            mid = window.db.create_meeting("Async")
            window.db.update_meeting(mid, status="completed", transcript="We talked about the launch.")
            window._open_meeting(mid)
            seen = {}

            def slow(transcript, settings, cleaner=None):
                seen["thread"] = threading.current_thread().name
                time.sleep(0.15)
                return "## Executive Summary\nLaunch talk."

            with patch("cadence.core.meeting_notes.generate_overview", slow):
                window._regenerate_meeting_summary()
                self.assertEqual(window._regen_btn.text(), "Summarizing...")
                self.assertFalse(window._regen_btn.isEnabled())
                self.assertNotEqual(seen.get("thread"), threading.current_thread().name)
                for _ in range(40):
                    _pump()
                    if window._regen_btn.isEnabled():
                        break
                    time.sleep(0.02)
            self.assertEqual(window._regen_btn.text(), "Regenerate Summary")
            self.assertIn("Launch", window.db.get_meeting(mid).overview)
            window.close(); window.deleteLater(); _pump()

    def test_meeting_row_delete_and_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _window(tmp)
            mid = window.db.create_meeting("Row")
            window.db.update_meeting(mid, status="completed", transcript="hello")
            window.refresh_meetings(); _pump()
            buttons = [b.text() for b in window.findChildren(QPushButton)]
            self.assertIn("Delete", buttons)
            window._on_meeting_progress(1, 4, "transcribe")
            self.assertIn("25%", window._meeting_status_lbl.text())
            self.assertIn("Chunk 1/4", window._meeting_status_lbl.text())
            window._on_meeting_progress(4, 4, "summary")
            self.assertEqual(window._meeting_status_lbl.text(), "Generating summary...")
            window._meeting_id = mid
            window._delete_selected_meeting(); _pump()
            self.assertIsNone(window.db.get_meeting(mid))
            window.close(); window.deleteLater(); _pump()


class TestRecovery(unittest.TestCase):
    def test_cancel_undo_and_home_recover(self) -> None:
        import wave

        from cadence.core.audio import RecordingResult
        from cadence.core.cleaner import CleanResult
        from cadence.core.controller import CadenceController

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "take.wav"
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                wf.writeframes(b"\x00\x10" * 1600)
            window = _window(tmp)
            toasts: list[str] = []
            window.db.set_setting("sound_cues", "false")
            controller = CadenceController(
                window.db,
                on_pill_state=lambda *a: None,
                on_audio_levels=lambda levels: None,
                on_history_changed=window.refresh_history,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
                on_toast=toasts.append,
            )
            controller._sound_cues_enabled = False
            window._bind_controller(controller)

            class Rec:
                def stop_and_save(self):
                    return RecordingResult(wav, 400, 0.2)

                def close(self) -> None:
                    return None

            controller.recorder = Rec()
            controller._focus_ready = __import__("threading").Event()
            controller._focus_ready.set()
            controller._active_mode = "toggle"
            controller._active_target_app = ""
            controller.transcriber.transcribe = lambda *a, **k: "recovered hello"
            controller.cleaner.clean = lambda *a, **k: CleanResult(cleaned_text="recovered hello", used_llm=True)
            controller.cancel_recording()
            entry = window.db.get_transcription(controller._undo_entry_id)
            self.assertEqual(entry.status, "cancelled")
            self.assertTrue(wav.is_file())
            controller.undo_cancel()
            done = None
            total_words = 0
            # The pipeline publishes clean_text slightly before it commits lifetime stats;
            # wait for BOTH so a loaded full-suite run can't race the assertion.
            for _ in range(160):
                _pump()
                done = window.db.get_transcription(entry.id)
                total_words = window.db.get_lifetime_stats().total_words
                if done and done.clean_text and total_words > 0:
                    break
                time.sleep(0.05)
            self.assertEqual(done.clean_text, "recovered hello")
            self.assertGreater(total_words, 0)
            other = window.db.create_transcription(str(wav), 400, status="cancelled")
            from PySide6.QtWidgets import QLabel, QProgressBar
            from cadence.ui.widgets import HomeFeedCard

            processing = window.db.get_transcription(other)
            window.db.update_transcription(other, status="processing")
            processing = window.db.get_transcription(other)
            card = HomeFeedCard(processing, on_copy=lambda t: None, on_retry=lambda i: None,
                                on_delete=lambda i: None, on_play=lambda p: False, on_toast=lambda m: None)
            self.assertTrue(card.findChildren(QProgressBar))
            window.db.update_transcription(other, status="cancelled", clean_text="")
            cancelled = window.db.get_transcription(other)
            card = HomeFeedCard(cancelled, on_copy=lambda t: None, on_retry=controller.retry_transcription,
                                on_delete=lambda i: None, on_play=lambda p: False, on_toast=lambda m: None)
            labels = [l for l in card.findChildren(QLabel) if "Recover" in l.text()]
            self.assertTrue(labels)
            labels[0].linkActivated.emit("recover")
            self.assertTrue(labels)
            labels[0].linkActivated.emit("recover")
            _pump()
            self.assertTrue(window.findChildren(QProgressBar))
            controller.retry_transcription(99999)
            self.assertTrue(any("Recovery couldn't be completed" in t for t in toasts))
            time.sleep(0.3)
            controller.on_history_changed = lambda: None
            controller.stop()
            window.close(); window.deleteLater(); _pump()
            time.sleep(0.2)


if __name__ == "__main__":
    unittest.main()
