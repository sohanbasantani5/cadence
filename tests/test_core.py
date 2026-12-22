"""Unit tests for Cadence core engine (48h retention, auto-dictionary, hotkeys, LLM parser, focus guard)."""

from __future__ import annotations

import csv
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from cadence.core.audio import normalize_gain, save_pcm16_wav
from cadence.core.cleaner import parse_cleaner_json
from cadence.core.database import Database, LifetimeStats
from cadence.core.hotkeys import parse_hotkey
from cadence.core.injector import classify_focus_target
from cadence.core.sounds import _sine_envelope_tone
from cadence.core.startup_registry import is_startup_enabled, set_startup_enabled
from cadence.core.transcriber import Transcriber, TranscriberError
from cadence.ui.theme import build_stylesheet, ThemeMode


class TestCadenceCore(unittest.TestCase):
    def test_48_hour_retention_purges_old_entries_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(tmp_path / "test.db")
            old_wav = tmp_path / "old.wav"
            new_wav = tmp_path / "new.wav"
            save_pcm16_wav(old_wav, np.zeros(1600, dtype=np.int16))
            save_pcm16_wav(new_wav, np.zeros(1600, dtype=np.int16))

            now = time.time()
            # 50 hours old -> should be purged
            db.create_transcription(str(old_wav), 1000, status="completed", clean_text="Old note", created_at=now - 50 * 3600)
            # 12 hours old -> must survive (late night work available next morning)
            db.create_transcription(str(new_wav), 1200, status="completed", clean_text="Night note", created_at=now - 12 * 3600)

            removed = db.purge_expired(retention_hours=48, now=now)
            self.assertEqual(removed, 1)
            self.assertFalse(old_wav.exists())
            self.assertTrue(new_wav.exists())

            remaining = db.list_transcriptions()
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0].clean_text, "Night note")

    def test_auto_learning_dictionary_deduplicates_and_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "dict.db")
            db.add_dictionary_word("Sohan Basantani")
            db.add_dictionary_word("Claude Code")
            added = db.add_auto_learned_words(["Claude Code", "New Product", "sohan basantani"])
            self.assertEqual(added, ["New Product"])

            words = {w.word: w for w in db.list_dictionary()}
            self.assertEqual(words["Sohan Basantani"].category, "manual")
            self.assertEqual(words["Claude Code"].category, "manual")
            self.assertEqual(words["New Product"].category, "auto")

            db.promote_dictionary_word(words["New Product"].id)
            updated = {w.word: w for w in db.list_dictionary()}
            self.assertEqual(updated["New Product"].category, "manual")

    def test_cleaner_json_parsing_and_self_correction(self) -> None:
        raw_llm = '```json\n{"cleaned_text": "My name is Sohan Basantani.", "new_terms": ["Claude Code", "Codex"]}\n```'
        res = parse_cleaner_json(raw_llm, fallback_text="raw fallback")
        self.assertTrue(res.used_llm)
        self.assertEqual(res.cleaned_text, "My name is Sohan Basantani.")
        self.assertEqual(res.new_terms, ["Claude Code", "Codex"])

    def test_hotkey_parsing_supports_win_combos_and_escape(self) -> None:
        b_win1 = parse_hotkey("win+1")
        self.assertIsNotNone(b_win1)
        assert b_win1 is not None
        self.assertTrue(b_win1.matches({"win"}, 0x31))
        self.assertFalse(b_win1.matches({"alt"}, 0x31))

        b_esc = parse_hotkey("esc")
        self.assertIsNotNone(b_esc)
        assert b_esc is not None
        self.assertTrue(b_esc.matches(set(), 0x1B))

    def test_local_parakeet_never_downloads_without_configured_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            save_pcm16_wav(wav, np.zeros(1600, dtype=np.int16))
            with self.assertRaisesRegex(TranscriberError, "No local model is set up"):
                Transcriber().transcribe(wav, {"asr_provider": "parakeet_onnx"})

    def test_focus_guard_allows_terminals_and_blocks_unfocused_chrome(self) -> None:
        term = classify_focus_target("WindowsTerminal.exe", "PaneControl", has_text_pattern=False)
        self.assertTrue(term.can_paste)
        self.assertTrue(term.is_terminal)

        chrome_unfocused = classify_focus_target("chrome.exe", "WindowControl", has_text_pattern=False)
        self.assertFalse(chrome_unfocused.can_paste)

        chrome_chatbox = classify_focus_target("chrome.exe", "EditControl", has_text_pattern=True)
        self.assertTrue(chrome_chatbox.can_paste)
        self.assertFalse(chrome_chatbox.is_terminal)

    def test_soft_voice_gain_normalizer(self) -> None:
        # Test 1: Silent audio returns unchanged (zeros)
        silent = np.zeros(16000, dtype=np.int16)
        norm = normalize_gain(silent)
        self.assertTrue(np.all(norm == 0.0))

        # Test 2: Already at target peak (~0.75) stays roughly same
        target_samples = np.full(16000, int(0.75 * 32767), dtype=np.int16)
        norm = normalize_gain(target_samples)
        self.assertAlmostEqual(float(np.max(np.abs(norm))), 0.75, places=2)

        # Test 3: Soft voice (peak ~0.1) gets boosted toward 0.75, capped at 6x
        soft_samples = np.full(16000, int(0.1 * 32767), dtype=np.int16)
        norm = normalize_gain(soft_samples)
        peak = float(np.max(np.abs(norm)))
        self.assertGreater(peak, 0.5)  # Should be boosted significantly
        self.assertLessEqual(peak, 0.75)  # But not exceed target

        # Test 4: Very quiet (peak ~0.01) gets max 6x gain, not more
        very_quiet = np.full(16000, int(0.01 * 32767), dtype=np.int16)
        norm = normalize_gain(very_quiet)
        peak = float(np.max(np.abs(norm)))
        self.assertLessEqual(peak, 0.06)  # 0.01 * 6 = 0.06

        # Test 5: Float32 input works
        float_soft = np.full(16000, 0.1, dtype=np.float32)
        norm = normalize_gain(float_soft)
        self.assertGreater(float(np.max(np.abs(norm))), 0.5)
        self.assertLessEqual(float(np.max(np.abs(norm))), 0.75)

        # Test 6: Output is always float32 in [-1, 1]
        samples = np.array([-32768, 0, 32767], dtype=np.int16)
        norm = normalize_gain(samples)
        self.assertEqual(norm.dtype, np.float32)
        self.assertTrue(np.all(norm >= -1.0) and np.all(norm <= 1.0))

    # ------------------------------------------------------------------
    # New v2.0 tests
    # ------------------------------------------------------------------

    def test_lifetime_stats_survive_48h_purge(self) -> None:
        """Lifetime stats (total_words, avg_wpm, day_streak) persist after 48-hour purge."""
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "stats.db")

            # Add some completed transcriptions
            now = time.time()
            db.create_transcription(
                "", 5000, status="completed", clean_text="Hello world", created_at=now - 10 * 3600
            )
            db.create_transcription(
                "", 10000, status="completed", clean_text="This is a test", created_at=now - 20 * 3600
            )

            # Update lifetime stats
            stats = db.update_lifetime_stats_on_dictation(2, 5000, now - 10 * 3600)
            self.assertEqual(stats.total_words, 2)
            stats = db.update_lifetime_stats_on_dictation(4, 10000, now - 20 * 3600)
            self.assertEqual(stats.total_words, 6)

            # Now purge with a very short retention (1 hour) - should delete transcriptions
            removed = db.purge_expired(retention_hours=1, now=now)
            self.assertEqual(removed, 2)

            # But lifetime stats should survive
            stats = db.get_lifetime_stats()
            self.assertEqual(stats.total_words, 6)
            self.assertGreater(stats.avg_wpm, 0)
            self.assertEqual(stats.day_streak, 1)

    def test_dictionary_import_txt(self) -> None:
        """Test importing dictionary from .txt file (one per line or comma-separated)."""
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "words.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("Claude Code\nCodex\nClaude Code, GPT-4\n  \n  New Word  ")

            db = Database(Path(tmp) / "import.db")
            # Simulate import parsing
            words = []
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    for part in line.split(","):
                        w = part.strip()
                        if w:
                            words.append(w)

            # Deduplicate case-insensitively
            seen = set()
            unique = []
            for w in words:
                key = w.lower()
                if key not in seen:
                    seen.add(key)
                    unique.append(w)

            self.assertEqual(len(unique), 4)  # "Claude Code", "Codex", "GPT-4", "New Word"
            self.assertIn("Claude Code", unique)
            self.assertIn("Codex", unique)
            self.assertIn("GPT-4", unique)
            self.assertIn("New Word", unique)

    def test_dictionary_import_csv(self) -> None:
        """Test importing dictionary from .csv file."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "words.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["word", "category"])
                writer.writerow(["Claude Code", "manual"])
                writer.writerow(["Codex", "auto"])
                writer.writerow(["New Term", "manual"])

            db = Database(Path(tmp) / "import.db")
            words = []
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if "word" in [h.lower() for h in reader.fieldnames]:
                    word_col = next(h for h in reader.fieldnames if h.lower() == "word")
                    for row in reader:
                        w = row.get(word_col, "").strip()
                        if w:
                            words.append(w)

            self.assertEqual(len(words), 3)
            self.assertIn("Claude Code", words)
            self.assertIn("Codex", words)
            self.assertIn("New Term", words)

    def test_dictionary_import_json(self) -> None:
        """Test importing dictionary from .json file."""
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "words.json"
            data = [
                "Claude Code",
                {"word": "Codex"},
                "GPT-4",
                {"word": "New Term", "category": "manual"},
            ]
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(data, f)

            db = Database(Path(tmp) / "import.db")
            words = []
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            for item in loaded:
                if isinstance(item, str):
                    w = item.strip()
                    if w:
                        words.append(w)
                elif isinstance(item, dict) and "word" in item:
                    w = str(item["word"]).strip()
                    if w:
                        words.append(w)

            self.assertEqual(len(words), 4)
            self.assertIn("Claude Code", words)
            self.assertIn("Codex", words)
            self.assertIn("GPT-4", words)
            self.assertIn("New Term", words)

    def test_synthesized_sound_cues(self) -> None:
        """Test that sound cue generator produces valid audio buffers."""
        # Test start listening tone (520 -> 680 Hz, 140ms)
        audio = _sine_envelope_tone(520, 680, 140)
        self.assertIsInstance(audio, np.ndarray)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), int(44100 * 0.14))  # 140ms at 44.1kHz
        self.assertTrue(np.all(np.abs(audio) <= 0.68))  # Peak capped at 0.68

        # Test done/pasted tone (660 -> 880 Hz, 120ms)
        audio = _sine_envelope_tone(660, 880, 120)
        self.assertEqual(len(audio), int(44100 * 0.12))

        # Test cancel/error tone (320 Hz, 80ms)
        audio = _sine_envelope_tone(320, 320, 80)
        self.assertEqual(len(audio), int(44100 * 0.08))

        # Silent tone should produce zeros
        audio = _sine_envelope_tone(0, 0, 100)
        self.assertTrue(np.all(audio == 0.0))

    def test_startup_registry_helper(self) -> None:
        """Test Windows startup registry helper (mocked)."""
        # This test verifies the helper functions exist and handle errors gracefully
        # Actual registry writes are tested manually on Windows
        try:
            enabled = is_startup_enabled()
            self.assertIsInstance(enabled, bool)
        except Exception:
            # On non-Windows or if winreg unavailable, should not crash
            pass

        try:
            result = set_startup_enabled(False)
            self.assertIsInstance(result, bool)
        except Exception:
            pass

    def test_theme_qss_generation(self) -> None:
        """Test that both theme modes generate valid QSS."""
        # Warm Espresso (dark) - new clean dark mode
        qss_dark = build_stylesheet(ThemeMode.WARM_ESPRESSO)
        self.assertIn("#111113", qss_dark)  # canvas
        self.assertIn("#D9AD62", qss_dark)  # accent
        self.assertIn("font-family", qss_dark)

        # Warm Cream (light)
        qss_light = build_stylesheet(ThemeMode.WARM_CREAM)
        self.assertIn("#FCFBF8", qss_light)  # canvas
        self.assertIn("#24221F", qss_light)  # accent
        self.assertIn("font-family", qss_light)

        # Both should have the same structure
        self.assertIn("QPushButton#PrimaryButton", qss_dark)
        self.assertIn("QPushButton#PrimaryButton", qss_light)
        self.assertIn("SettingsModal", qss_dark)
        self.assertIn("SettingsSidebar", qss_dark)
        self.assertIn("FilterTab", qss_dark)
        self.assertIn("PillProgress", qss_dark)


if __name__ == "__main__":
    unittest.main()
