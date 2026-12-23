"""Acceptance tests for the instant deterministic Light cleanup engine.

Light mode must be local, instant and conservative: no LLM, no paraphrase, no
guessing misheard words without an explicit correction trigger or dictionary entry.
"""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from unittest import mock

from cadence.config import DEFAULT_SETTINGS
from cadence.core.cleaner import TranscriptCleaner, light_output_is_safe
from cadence.core.hotkeys import normalize_shortcut, parse_hotkey, validate_shortcut
from cadence.core.light_cleanup import light_clean


def _settings(**overrides: str) -> dict[str, str]:
    settings = dict(DEFAULT_SETTINGS)
    settings.update({"cleanup_level": "light", "enable_llm_cleanup": "false"})
    settings.update(overrides)
    return settings


class TestLightCleanupAcceptance(unittest.TestCase):
    def test_01_fillers_and_single_correction(self) -> None:
        result = light_clean("um so I think we should uh meet at 2 actually 3")
        # "so" may be kept (conservative); the correction must win.
        self.assertIn(result, ("I think we should meet at 3.", "So I think we should meet at 3."))

    def test_02_no_wait_correction(self) -> None:
        self.assertEqual(light_clean("send it to John no wait to Jane"), "Send it to Jane.")

    def test_03_no_trigger_never_guesses(self) -> None:
        self.assertEqual(
            light_clean("send the report to caption"),
            "Send the report to caption.",
        )

    def test_04_actually_before_a_replacement(self) -> None:
        self.assertEqual(
            light_clean("send the report to caption actually to marketing"),
            "Send the report to marketing.",
        )

    def test_05_plain_sentence(self) -> None:
        self.assertEqual(
            light_clean("I want to go to the store and buy milk"),
            "I want to go to the store and buy milk.",
        )

    def test_06_capitalize_and_period(self) -> None:
        self.assertEqual(light_clean("this is a test"), "This is a test.")

    def test_07_standalone_i(self) -> None:
        self.assertEqual(light_clean("i think i can do it"), "I think I can do it.")

    def test_08_chained_corrections(self) -> None:
        self.assertEqual(light_clean("let's meet at 2, actually 3, no wait 4"), "Let's meet at 4.")

    def test_09_instruction_is_preserved_as_text(self) -> None:
        self.assertEqual(
            light_clean("make it more professional and fix grammar"),
            "Make it more professional and fix grammar.",
        )

    def test_10_benchmark_300_words_under_50ms(self) -> None:
        text = " ".join(
            (
                "so I think we should meet at the office tomorrow and review the new design "
                "with the team because the deadline is friday "
            ).split() * 30
        )
        text = " ".join(text.split()[:300])
        light_clean(text)  # warm the starter-dictionary cache
        best = min(self._time(lambda: light_clean(text)) for _ in range(3))
        self.assertLess(best, 0.050, f"Light cleanup took {best * 1000:.1f} ms")

    @staticmethod
    def _time(fn) -> float:
        started = time.perf_counter()
        fn()
        return time.perf_counter() - started


class TestLightEngineSettings(unittest.TestCase):
    def test_new_defaults_are_light_with_llm_on(self) -> None:
        self.assertEqual(DEFAULT_SETTINGS["cleanup_level"], "light")
        self.assertEqual(DEFAULT_SETTINGS["enable_llm_cleanup"], "true")

    def test_light_never_calls_a_provider(self) -> None:
        cleaner = TranscriptCleaner()
        try:
            with mock.patch(
                "cadence.core.cleaner.build_providers",
                side_effect=AssertionError("Light mode must not build providers"),
            ):
                result = cleaner.clean(
                    "um this is a test",
                    dictionary_words=[],
                    target_app="",
                    settings=_settings(),
                )
        finally:
            cleaner.close()
        self.assertFalse(result.used_llm)
        self.assertEqual(result.provider, "light")
        self.assertEqual(result.cleaned_text, "This is a test.")

    def test_none_returns_raw(self) -> None:
        cleaner = TranscriptCleaner()
        try:
            result = cleaner.clean(
                "  um raw   text  ",
                dictionary_words=[],
                target_app="",
                settings=_settings(cleanup_level="none"),
            )
        finally:
            cleaner.close()
        self.assertEqual(result.cleaned_text, "um raw text")
        self.assertEqual(result.provider, "none")

    def test_dictionary_spelling_rule_and_snippet_expand(self) -> None:
        result = light_clean(
            "send it to get hub now",
            dictionary_words=["get hub -> GitHub"],
        )
        self.assertEqual(result, "Send it to GitHub now.")


class TestLocalEngineLabel(unittest.TestCase):
    def test_label_names_active_model_and_device(self) -> None:
        from cadence.core import gpu
        from cadence.core.transcriber import ENGINE_LOCAL, local_engine_label

        self.assertEqual(local_engine_label({}), ENGINE_LOCAL)  # nothing chosen: old default text
        turbo = {"asr_model_id": "whisper_large_v3_turbo"}
        with mock.patch.object(gpu, "ACTIVE", False):
            self.assertEqual(local_engine_label(turbo), "Local Whisper Large V3 Turbo (INT8) · CPU")
        with mock.patch.object(gpu, "ACTIVE", True):
            self.assertTrue(local_engine_label(turbo).endswith("· GPU"))


class TestLocalWhisperRecognize(unittest.TestCase):
    def test_long_audio_is_windowed_language_set_and_non_latin_dropped(self) -> None:
        import numpy as np

        from cadence.core.transcriber import WHISPER_WINDOW_S, _recognize_local

        rate = 16000
        calls: list[tuple[int, object]] = []
        korean = "\ub178\ub780 \ub098\uc640\ub3c4"  # a Korean hallucination
        replies = iter(["first part", korean, korean, "last part"])  # the Korean window is retried once

        class FakeModel:
            def recognize(self, samples, sample_rate, language=None):
                calls.append((samples.size, language))
                return next(replies)

        audio = np.random.default_rng(0).normal(0, 0.1, rate * 70).astype(np.float32)
        audio[int(rate * 25):int(rate * 25.5)] = 0.0  # a pause for the first cut
        text = _recognize_local(FakeModel(), audio, rate, {"parakeet_model_name": "whisper", "asr_language": "auto"})
        self.assertEqual(text, "first part last part")  # the non-Latin (Korean) window is dropped
        self.assertTrue(all(size <= rate * WHISPER_WINDOW_S for size, _ in calls))
        self.assertEqual([lang for _, lang in calls], [None, None, "hi", None])  # Auto, one Hindi retry
        self.assertEqual(sum(size for size, lang in calls if lang is None), audio.size)  # nothing lost

    def test_parakeet_is_one_plain_call(self) -> None:
        import numpy as np

        from cadence.core.transcriber import _recognize_local

        class FakeModel:
            def recognize(self, samples, sample_rate):
                return "hello world"

        audio = np.zeros(16000 * 40, dtype=np.float32)
        self.assertEqual(_recognize_local(FakeModel(), audio, 16000, {"parakeet_model_name": "nemo-parakeet-tdt-0.6b-v3"}), "hello world")


class TestHinglishScript(unittest.TestCase):
    def test_devanagari_becomes_roman_hinglish(self) -> None:
        from cadence.core.transcriber import romanize_devanagari

        self.assertEqual(romanize_devanagari("\u0915\u0932 \u092e\u0940\u091f\u093f\u0902\u0917 \u0939\u0948"), "kal meeting hai")
        self.assertEqual(romanize_devanagari("So the Cadence app"), "So the Cadence app")

    def test_local_whisper_retries_urdu_as_hindi_and_auto_sends_no_language(self) -> None:
        import numpy as np

        from cadence.core.transcriber import _recognize_local

        calls: list[object] = []
        urdu, hindi = "\u06a9\u0644 \u0645\u06cc\u0679\u0646\u06af", "\u0915\u0932 \u092e\u0940\u091f\u093f\u0902\u0917"

        class FakeModel:
            def recognize(self, samples, sample_rate, **kwargs):
                calls.append(kwargs.get("language"))
                return urdu if not kwargs.get("language") else hindi

        audio = np.random.default_rng(2).normal(0, 0.08, 16000 * 3).astype(np.float32)  # speech-level noise
        text = _recognize_local(FakeModel(), audio, 16000, {"parakeet_model_name": "whisper", "asr_language": "auto"})
        self.assertEqual(calls, [None, "hi"])  # Auto first (no forced English), then Hindi retry
        self.assertEqual(text, hindi)  # kept for the cleaner to romanize

    def test_cleaner_transliterates_with_llm_and_falls_back_to_rules(self) -> None:
        hindi = "\u092d\u093e\u0908 \u0915\u0932 \u092e\u0940\u091f\u093f\u0902\u0917 \u0939\u0948"
        cleaner = TranscriptCleaner()
        try:
            no_key = cleaner.clean(hindi, dictionary_words=[], target_app="", settings=_settings())
            self.assertEqual(no_key.cleaned_text, "Bhai kal meeting hai.")
            with mock.patch.object(cleaner, "_complete", return_value="bhai kal meeting hai"):
                llm = cleaner._transliterate(hindi, _settings(llm_api_key="test"))
            self.assertEqual(llm, "bhai kal meeting hai")
            with mock.patch.object(cleaner, "_complete", return_value="Brother, there is a meeting tomorrow and we must all attend it"):
                guarded = cleaner._transliterate(hindi, _settings(llm_api_key="test"))
            self.assertEqual(guarded, "bhai kal meeting hai")  # translation rejected -> letter rules
        finally:
            cleaner.close()


class TestDictionaryEdit(unittest.TestCase):
    def test_case_only_edit_is_saved(self) -> None:
        import tempfile
        from pathlib import Path

        from cadence.core.database import Database

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            db.add_dictionary_word("grok api -> groq api")
            word = next(w for w in db.list_dictionary() if "grok" in w.word)
            self.assertIsNone(db.update_dictionary_word(word.id, "Grok API -> Groq API"))
            self.assertIn("Grok API -> Groq API", [w.word for w in db.list_dictionary()])


class TestWhisperHint(unittest.TestCase):
    def test_english_only_hint_has_no_hinglish_words_but_keeps_terms(self) -> None:
        from cadence.core.transcriber import build_whisper_prompt

        english = build_whisper_prompt(["Cadence"], ["Wispr Flow"], english_only=True)
        self.assertNotIn("karunga", english)
        self.assertIn("Cadence", english)
        self.assertIn("Wispr Flow", english)
        self.assertIn("karunga", build_whisper_prompt(["Cadence"]))  # default stays Hinglish-friendly


class TestNoiseEcho(unittest.TestCase):
    """Background noise made Whisper read back its hint: "git install, node, cargo, cd, ls, git, load..."."""

    HINT = "Names and terms: Groq, npm install, npm run build, git status, git push, pip install, node, cargo, cd, ls, mkdir, curl"
    NOISE = "git install, node, cargo, cd, ls, git, load, git, load, git, load, git, load, git, load, npm run, git install, node, cargo, cd, ls"

    def test_noise_segment_is_dropped_real_speech_kept(self) -> None:
        from cadence.core.transcriber import text_from_verbose

        real = "If you want we can download the Shruti model also, then run npm install to get started."
        payload = {"segments": [
            {"text": real, "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 1.3},
            {"text": self.NOISE, "no_speech_prob": 0.2, "avg_logprob": -0.4, "compression_ratio": 1.9},
        ]}
        self.assertEqual(text_from_verbose(payload, self.HINT), real)

    def test_repetition_loop_dropped_by_compression_ratio(self) -> None:
        from cadence.core.transcriber import text_from_verbose

        payload = {"segments": [{"text": "All right. All right. All right.", "no_speech_prob": 0.1,
                                 "avg_logprob": -0.3, "compression_ratio": 3.1}]}
        self.assertEqual(text_from_verbose(payload, self.HINT), "")

    def test_tiny_shell_words_are_not_in_the_hint(self) -> None:
        from cadence.core.database import starter_priority_terms
        from cadence.core.transcriber import build_whisper_prompt

        words = build_whisper_prompt([], starter_priority_terms(), english_only=True).replace(",", " ").split()
        for tiny in ("cd", "ls", "node", "cat", "dir"):
            self.assertNotIn(tiny, words)


class TestSpokenNumbersAndRepeats(unittest.TestCase):
    """Real phrases from the user's dictation: numbers stayed as words and repeats stayed in."""

    def test_dates_amounts_and_percent_become_digits(self) -> None:
        self.assertEqual(light_clean("the deadline is twenty third of december"), "The deadline is 23rd of December.")
        self.assertEqual(light_clean("budget is four lakh fifty thousand rupees"), "Budget is \u20b94,50,000.")
        self.assertEqual(light_clean("we need two crore rupees"), "We need \u20b92,00,00,000.")
        self.assertEqual(light_clean("about fifty percent done"), "About 50% done.")
        self.assertEqual(light_clean("thirty first of march"), "31st of March.")  # not "31St"

    def test_ordinary_speech_is_never_turned_into_digits(self) -> None:
        for text in ("one of them is ready", "fifty thousand people came", "I will march on Monday"):
            self.assertEqual(light_clean(text).rstrip("."), text[0].upper() + text[1:])

    def test_repeated_phrase_collapses_but_emphasis_stays(self) -> None:
        self.assertEqual(light_clean("send it on send it on thursday"), "Send it on Thursday.")
        self.assertEqual(light_clean("it was very very good"), "It was very very good.")
        self.assertEqual(light_clean("I think so. I think so."), "I think so. I think so.")


class TestLlmNumberAndParagraphSafety(unittest.TestCase):
    def test_guessed_number_is_reverted_so_the_rest_of_the_answer_survives(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        baseline = "The budget is your fourth \u20b950,000 and the deadline is 23rd of December. We should use github."
        llm = "The budget is forty\u2011five thousand rupees and the deadline is 23rd of December. We should use GitHub."
        self.assertFalse(light_output_is_safe(llm, baseline))  # a guessed number is refused...
        fixed = merge_safe_edits(llm, baseline)
        self.assertIn("\u20b950,000", fixed)  # ...the heard number is put back,
        self.assertIn("GitHub", fixed)  # ...and the good capitalisation is kept.
        self.assertTrue(light_output_is_safe(fixed, baseline))

    def test_non_number_changes_are_never_touched_by_the_number_restore(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        self.assertEqual(merge_safe_edits("Send it on Thursday.", "send it on send it on thursday"),
                         "Send it on Thursday.")

    def test_blank_line_after_every_sentence_is_reflowed(self) -> None:
        from cadence.core.cleaner import tidy_paragraphs

        spaced = "\n\n".join(f"Sentence {i} here." for i in range(1, 9))
        tidy = tidy_paragraphs(spaced)
        self.assertEqual(len(tidy.split("\n\n")), 2)
        good = "One. Two. Three.\n\nFour. Five. Six."
        self.assertEqual(tidy_paragraphs(good), good)  # a sensible layout is left alone


class TestPerEditAcceptance(unittest.TestCase):
    """The AI's answer is judged edit by edit: good edits stay, one bad edit no longer rejects all."""

    TERMS = ["Cadence", "Wispr Flow", "Groq", "GitHub", "Figma", "DaVinci Resolve"]

    def test_misheard_known_terms_are_fixed_and_capitalised(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        baseline = "I will mention a few names cadence, wispf, groq, github, figma and davinci as well."
        llm = "I will mention a few names: Cadence, Wispr Flow, Groq, GitHub, Figma and DaVinci Resolve."
        merged = merge_safe_edits(llm, baseline, self.TERMS)
        self.assertIn("Wispr Flow", merged)  # "wispf" judged with its neighbour as one known term
        self.assertIn("DaVinci Resolve", merged)  # the missing last word of a known term
        self.assertIn("GitHub", merged)
        self.assertTrue(light_output_is_safe(merged, baseline, self.TERMS))

    def test_one_bad_edit_is_undone_without_losing_the_good_ones(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        baseline = "the fourth was the film words, fifth was the noise and the third one was one minute"
        llm = "The fourth was the film burn, fifth was the noise, and the third one was one minute."
        self.assertFalse(light_output_is_safe(llm, baseline))  # the old all-or-nothing answer
        merged = merge_safe_edits(llm, baseline)
        self.assertIn("film words", merged)  # the invented word is replaced by what was said
        self.assertNotIn("burn", merged)
        self.assertTrue(merged.startswith("The fourth"))  # the model's capital and comma are kept
        self.assertTrue(light_output_is_safe(merged, baseline))

    def test_a_long_deleted_clause_is_put_back_but_a_short_false_start_stays_deleted(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        baseline = "after that I will say something correct myself so send it on Thursday and I think we should actually move the call"
        llm = "Send it on Thursday and actually move the call."
        merged = merge_safe_edits(llm, baseline)
        self.assertIn("say something correct myself", merged)  # 6+ content words: real content, restored
        self.assertNotIn("I think we should", merged)  # a short false start stays removed

    def test_good_text_passes_through_unchanged(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        text = "Send it to Jane. She will review it today."
        self.assertEqual(merge_safe_edits(text, "send it to Jane she will review it today"), text)


class TestSpokenLists(unittest.TestCase):
    def test_three_ordinals_in_order_become_a_numbered_list(self) -> None:
        # Real dictation: Whisper glued "second." / "third." to the end of the previous sentence.
        text = (
            "this is a long test before I keep talking without stopping first I want to check that "
            "nothing gets lost second. I want to see that every sentence starts with a capital letter "
            "third. I will mention a few names. Then some numbers."
        )
        result = light_clean(text)
        self.assertEqual(result.split("\n")[0], "This is a long test before I keep talking without stopping.")
        self.assertIn("\n1. I want to check that nothing gets lost.", result)
        self.assertIn("\n2. I want to see that every sentence starts with a capital letter.", result)
        self.assertIn("\n3. I will mention a few names.", result)
        self.assertTrue(result.endswith("\n\nThen some numbers."))  # text after the list stays a paragraph

    def test_ordinary_use_of_first_second_is_never_a_list(self) -> None:
        for text, expected in (
            ("fix the transcription speed first then the accuracy", "Fix the transcription speed first then the accuracy."),
            ("first I did this and second I did that", "First I did this and second I did that."),  # only two
            ("He finished second. She came third.", "He finished second. She came third."),
        ):
            self.assertEqual(light_clean(text), expected)

    def test_list_survives_the_post_llm_polish(self) -> None:
        from cadence.core.cleaner import _light_polish

        text = "Intro line.\n1. One thing.\n2. Another thing.\n3. A third thing."
        self.assertEqual(_light_polish(text, [], ""), text)


class TestSilenceGate(unittest.TestCase):
    """Whisper writes fluent text for silence ("In this video, I will show you how to install...")."""

    def _audio(self, speech_seconds: float, silence_seconds: float, rate: int = 16000):
        import numpy as np

        rng = np.random.default_rng(1)
        speech = rng.normal(0, 0.08, int(rate * speech_seconds)).astype(np.float32)  # about -22 dBFS
        silence = rng.normal(0, 0.002, int(rate * silence_seconds)).astype(np.float32)  # about -54 dBFS
        silence[::rate * 2] = 0.05  # a click every 2 s, as measured in the user's real silent stretch
        return speech, silence

    def test_speech_fraction_separates_speech_from_a_clicky_silence(self) -> None:
        import numpy as np

        from cadence.core.transcriber import MIN_SPEECH_FRACTION, speech_fraction

        speech, silence = self._audio(6, 20)
        self.assertGreater(speech_fraction(speech, 16000), 0.5)
        self.assertLess(speech_fraction(silence, 16000), MIN_SPEECH_FRACTION)
        self.assertGreater(speech_fraction(np.concatenate([speech, silence]), 16000), MIN_SPEECH_FRACTION)

    def test_a_silent_slice_is_never_transcribed(self) -> None:
        from cadence.core.transcriber import Transcriber

        _, silence = self._audio(0, 22)
        with mock.patch.object(Transcriber, "transcribe", side_effect=AssertionError("silence reached Whisper")):
            self.assertEqual(Transcriber().transcribe_samples(silence, 16000, {"asr_provider": "auto"}), "")

    def test_segment_over_silence_is_dropped_but_real_speech_kept(self) -> None:
        from cadence.core.transcriber import text_from_verbose

        payload = {"segments": [
            {"start": 0.0, "end": 4.0, "text": "Send it on Thursday.", "no_speech_prob": 0.1, "avg_logprob": -0.2},
            {"start": 4.0, "end": 12.0, "text": "In this video, I will show you how to install a new web browser.",
             "no_speech_prob": 0.2, "avg_logprob": -0.3},
        ]}
        quiet_after_4s = lambda start, end: start >= 4.0
        self.assertEqual(text_from_verbose(payload, "", quiet_after_4s), "Send it on Thursday.")
        # The same words, spoken: kept (no phrase blacklist).
        self.assertIn("In this video", text_from_verbose(payload, "", lambda s, e: False))


class TestRound4(unittest.TestCase):
    def test_list_may_start_at_second_and_keeps_spoken_numbers(self) -> None:
        # Real retest: the user said "second, third, fourth, fifth" and skipped "first".
        result = light_clean(
            "this is the test second I want to check the cut third I want capitals "
            "fourth I will mention names fifth some numbers. Then the end."
        )
        self.assertIn("\n2. I want to check the cut.", result)
        self.assertIn("\n5. Some numbers.", result)
        self.assertNotIn("1.", result)
        self.assertTrue(result.endswith("\n\nThen the end."))

    def test_sound_captions_are_removed(self) -> None:
        from cadence.core.transcriber import strip_nonspeech

        self.assertEqual(strip_nonspeech("*laughter* - *cough* Thank you."), "Thank you.")
        self.assertEqual(strip_nonspeech("[Music] Okay so we [BLANK_AUDIO] open the file"), "Okay so we open the file")

    def test_outro_sentence_inside_real_speech_is_removed_but_real_video_talk_stays(self) -> None:
        from cadence.core.transcriber import strip_nonspeech

        self.assertEqual(
            strip_nonspeech("We reached a good level. If you like this video, please subscribe to our channel. Now learn it."),
            "We reached a good level. Now learn it.",
        )
        for real in ("In this video I will show the edit.", "Please subscribe to my newsletter for updates."):
            self.assertEqual(strip_nonspeech(real), real)

    def test_non_breaking_hyphen_is_normalised(self) -> None:
        from cadence.core.cleaner import _light_polish

        self.assertEqual(_light_polish("Cut to b\u2011roll of the street.", [], ""), "Cut to b-roll of the street.")


class TestRound5(unittest.TestCase):
    def test_restart_keeps_only_the_second_try(self) -> None:
        # The user's real dictation: misspoke, said "Sorry", started the sentence again.
        raw = "Fifth, the budget is 4 lakh 20 Sorry, the budget is 4 lakh 50 thousand rupees and the deadline is 23rd of December."
        self.assertIn("the budget is \u20b94,50,000 and the deadline is 23rd of December.", light_clean(raw))
        self.assertEqual(light_clean("the budget is four lakh the budget is four lakh fifty thousand rupees"),
                         "The budget is \u20b94,50,000.")

    def test_two_real_clauses_are_not_a_restart(self) -> None:
        self.assertEqual(light_clean("I think it is good and I think it is fine"), "I think it is good and I think it is fine.")

    def test_apologies_and_actually_keep_every_word(self) -> None:
        for text in ("I am sorry for being late", "I'm so sorry about that", "sorry I could not come", "I am actually on my way"):
            self.assertEqual(light_clean(text), text[0].upper() + text[1:] + ".")
        self.assertEqual(light_clean("send it to John sorry to Jane"), "Send it to Jane.")

    def test_flattened_list_gets_its_numbers_back(self) -> None:
        from cadence.core.cleaner import restore_list_layout

        base = ("Today I plan the shoot.\n2. I check the cut at 20 seconds.\n3. Every sentence needs a capital."
                "\n4. I mention Cadence and Groq.")
        llm = "Today I plan the shoot. I check the cut at 20 seconds. Every sentence needs a capital. I mention Cadence and Groq."
        self.assertEqual(restore_list_layout(llm, base), base)
        self.assertEqual(restore_list_layout("Something else entirely.", base), "Something else entirely.")

    def test_lost_sentence_ending_is_put_back(self) -> None:
        from cadence.core.cleaner import merge_safe_edits

        merged = merge_safe_edits("It has not. We compare it with the above one.",
                                  "it has not done that and now we compare it with the above one and see what changed in the result")
        self.assertIn("what changed in the result", merged)


class TestRound6(unittest.TestCase):
    def test_a_rule_whose_output_contains_its_input_is_applied_only_once(self) -> None:
        # Real bug: "Large V3 Turbo" came out as "Whisper Whisper Whisper Large v3 Turbo." because the same
        # user rule was applied three times to one dictation and each pass added another "Whisper".
        from cadence.core.cleaner import apply_phonetic_repairs

        rules = {"Large V3 Turbo": "Whisper Large v3 Turbo"}
        for start, expected in (
            ("Large V3 Turbo", "Whisper Large v3 Turbo"),
            ("Whisper Large V3 Turbo", "Whisper Large V3 Turbo"),
            ("I use the Large V3 Turbo model", "I use the Whisper Large v3 Turbo model"),
        ):
            text = start
            for _ in range(4):
                text = apply_phonetic_repairs(text, rules)
            self.assertEqual(text, expected)
        self.assertEqual(apply_phonetic_repairs("open the grok api key", {"grok api key": "Groq API key"}), "open the Groq API key")

    def test_whole_dictation_with_a_looping_rule_is_stable(self) -> None:
        result = light_clean("Large V3 Turbo", dictionary_words=["Large V3 Turbo -> Whisper Large v3 Turbo"])
        self.assertEqual(result.count("Whisper"), 1)

    def test_davinci_as_well_becomes_davinci_resolve(self) -> None:
        self.assertEqual(light_clean("I will mention Groq and DaVinci as well"), "I will mention Groq and DaVinci Resolve.")


class TestNumbersAsWordsOrDigits(unittest.TestCase):
    def test_a_label_before_a_number_writes_digits(self) -> None:
        self.assertEqual(light_clean("today is day one"), "Today is day 1.")
        self.assertEqual(light_clean("chapter three is done"), "Chapter 3 is done.")
        self.assertEqual(light_clean("shot twenty four is the best take"), "Shot 24 is the best take.")

    def test_ordinary_one_stays_a_word(self) -> None:
        for text in ("one of my friends is very very good", "one of the things is very good", "I have two cameras",
                     "day one of the shoot"):
            self.assertEqual(light_clean(text).rstrip("."), text[0].upper() + text[1:] if text != "day one of the shoot" else "Day one of the shoot")


class TestHintEchoShortPhrase(unittest.TestCase):
    def test_a_short_real_phrase_made_of_known_terms_is_kept(self) -> None:
        # Real bug: saying just "Large V3 Turbo" gave "No speech detected", because every word was in the hint.
        from cadence.core.transcriber import is_hint_echo

        hint = "Names and terms: Groq, npm install, git push, Large V3 Turbo, Groq API key, cargo, node"
        self.assertFalse(is_hint_echo("Large V3 Turbo", hint))
        self.assertFalse(is_hint_echo("Groq API key", hint))
        self.assertTrue(is_hint_echo("git push, node, cargo, npm install, git push, node, cargo, npm install", hint))


class TestPinAndRanking(unittest.TestCase):
    def test_pin_moves_a_word_to_the_top_keeps_it_and_unpins(self) -> None:
        import tempfile

        from cadence.core.database import Database

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            db.add_dictionary_word("alpha", category="auto")
            db.add_dictionary_word("zebra", category="auto")
            zid = next(w.id for w in db.list_dictionary() if w.word == "zebra")
            self.assertTrue(db.toggle_pin_dictionary_word(zid))
            words = db.list_dictionary()
            pinned = [w.word for w in words if w.pinned]
            self.assertIn("zebra", pinned)  # pinned words are at the top of the list...
            self.assertEqual(words[: len(pinned)][0].pinned, True)
            self.assertIn("zebra", db.get_dictionary_words_list()[: len(pinned)])  # ...and first for the speech hint
            self.assertTrue(words[0].pinned)
            self.assertEqual(words[0].category, "manual")  # pinning also keeps an auto-learned word
            self.assertFalse(db.toggle_pin_dictionary_word(zid))
            self.assertFalse(next(w for w in db.list_dictionary() if w.word == "zebra").pinned)

    def test_speech_hint_follows_what_the_user_says(self) -> None:
        from cadence.core.database import rank_terms_by_recent_use

        terms = ["Kubernetes", "invoice", "hemoglobin", "metformin", "CapCut"]
        ranked = rank_terms_by_recent_use(terms, "the invoice is paid. send the invoice. hemoglobin is low")
        self.assertEqual(ranked[:2], ["invoice", "hemoglobin"])  # most used first
        self.assertEqual(set(ranked), set(terms))  # nothing is lost
        self.assertEqual(rank_terms_by_recent_use(terms, ""), terms)


class TestCurrency(unittest.TestCase):
    def test_money_words_get_the_right_symbol(self) -> None:
        for spoken, written in (
            ("it costs five dollars", "It costs $5."),
            ("the fee is twenty five euros", "The fee is \u20ac25."),
            ("send me two hundred fifty dollars", "Send me $250."),
            ("it was fifty thousand yen", "It was \u00a550,000."),
            ("three million dollars", "$3,000,000."),
            ("four lakh fifty thousand rupees", "\u20b94,50,000."),
            ("5 dollars for coffee", "$5 for coffee."),
        ):
            self.assertEqual(light_clean(spoken), written)

    def test_pounds_of_rice_is_not_money(self) -> None:
        self.assertEqual(light_clean("I bought five pounds of rice"), "I bought five pounds of rice.")


class TestDesignSwitch(unittest.TestCase):
    def test_classic_is_the_original_stylesheet_and_refined_only_adds_to_it(self) -> None:
        from cadence.config import ThemeMode
        from cadence.ui.theme import BRAND_INDIGO, build_stylesheet

        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            classic = build_stylesheet(mode, "classic")
            refined = build_stylesheet(mode, "refined")
            self.assertEqual(classic, build_stylesheet(mode))  # Classic is the default call, unchanged
            self.assertTrue(refined.startswith(classic))  # Refined = Classic + one appended layer
            self.assertIn(BRAND_INDIGO, refined)
            self.assertNotIn(BRAND_INDIGO, classic)

    def test_the_settings_buttons_switch_and_remember_the_design(self) -> None:
        import tempfile

        from cadence.core.database import Database
        from cadence.ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            self.assertEqual(db.get_setting("ui_design", ""), "refined")  # the new default
            window = MainWindow(db, on_retry=lambda x: None, on_history_changed=lambda: None,
                                on_dictionary_changed=lambda: None, on_open_window=lambda: None)
            window._set_dict_add_mode("single")
            self.assertEqual(window._dict_mode_buttons["single"].property("active"), "true")
            window.close()


class TestNavHoldStaysNeutral(unittest.TestCase):
    """Real bug: holding a sidebar button turned it purple. Only the SELECTED page may be indigo."""

    def test_hover_and_pressed_rules_have_no_indigo_but_selected_does(self) -> None:
        import re

        from cadence.config import ThemeMode
        from cadence.ui.theme import refined_layer

        for mode in (ThemeMode.WARM_CREAM, ThemeMode.WARM_ESPRESSO):
            layer = refined_layer(mode)
            for selector in ("QPushButton#NavButton:hover", "QPushButton#NavButton:pressed",
                             "QFrame#FeedRow:hover", "QFrame#RowCard:hover, QFrame#DictionaryRow:hover"):
                block = re.search(re.escape(selector) + r" \{(.*?)\}", layer, re.S)
                self.assertIsNotNone(block, selector)
                self.assertNotIn("99, 102, 241", block.group(1), selector)  # the indigo tint
                self.assertNotIn("6366F1", block.group(1).upper(), selector)
            selected = re.search(r'QPushButton#NavButton\[active="true"\] \{(.*?)\}', layer, re.S).group(1)
            self.assertNotIn("99, 102, 241", selected)  # the selected page is black/grey too, no indigo
            self.assertNotIn("indigo_text", selected)
            label = re.search(r'QPushButton#NavButton\[active="true"\] QLabel#NavLabel \{(.*?)\}', layer, re.S).group(1)
            self.assertNotIn("A5A7FF", label.upper())
            self.assertNotIn("4F46E5", label.upper())


class TestSmallWordGuard(unittest.TestCase):
    """The Light LLM pass may fix punctuation, capitals and names; dropping or adding "the" / "I" means it
    rewrote the user's words (real bug: "Budget is...", "I Fifth.")."""

    def test_dropped_or_added_small_words_are_flagged(self) -> None:
        from cadence.core.cleaner import small_words_changed

        base = "The budget is 4,50,000. Fifth, I want to build an app."
        self.assertTrue(small_words_changed("Budget is 4,50,000. Fifth, I want to build an app.", base))  # dropped "The"
        self.assertTrue(small_words_changed("The budget is 4,50,000. I Fifth. I want to build an app.", base))  # added "I"

    def test_punctuation_capitals_and_a_to_an_are_not_flagged(self) -> None:
        from cadence.core.cleaner import small_words_changed

        base = "the budget is 4,50,000 fifth i want a apple"
        self.assertFalse(small_words_changed("The budget is 4,50,000. Fifth, I want an apple.", base))


class TestSorryRestarts(unittest.TestCase):
    """A restart keeps only its second try when the second try repeats the opening words. Apologies and
    a different second try keep both. Locks in the behaviour the user checked by hand."""

    def test_repeated_opening_keeps_only_the_second_try(self) -> None:
        self.assertEqual(light_clean("I want to read a book with my phone sorry I want to read a book inside my phone"),
                         "I want to read a book inside my phone.")
        self.assertEqual(light_clean("I want to read a book with my phone, sorry, I want to read a book inside my phone"),
                         "I want to read a book inside my phone.")

    def test_lakh_restart_with_spoken_figure(self) -> None:
        self.assertEqual(light_clean("the budget is four lakh 20 sorry the budget is four lakh fifty thousand"),
                         "The budget is 4,50,000.")

    def test_apology_is_untouched(self) -> None:
        self.assertEqual(light_clean("I am sorry for being late"), "I am sorry for being late.")

    def test_different_figures_keep_both(self) -> None:
        # User decision: "4,00,000 sorry 4,50,000" keeps both budgets, even though the sentences repeat.
        self.assertEqual(light_clean("the budget is 4,00,000 sorry the budget is 4,50,000"),
                         "The budget is 4,00,000 sorry the budget is 4,50,000.")

    def test_different_second_try_keeps_both(self) -> None:
        self.assertEqual(light_clean("I want to build an app like Wispr Flow sorry actually I want to dictate a memo"),
                         "I want to build an app like Wispr Flow sorry actually I want to dictate a memo.")


class TestClaudeSonnetFix(unittest.TestCase):
    def test_clods_on_it_becomes_claude_sonnet(self) -> None:
        self.assertEqual(light_clean("I will use the DeepSeek and clods on it to write the script"),
                         "I will use the DeepSeek and Claude Sonnet to write the script.")


class TestAutoLearnHygiene(unittest.TestCase):
    def test_case_or_spacing_only_rules_are_not_auto_saved(self) -> None:
        import tempfile

        from cadence.core.database import Database

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "t.db")
            self.assertFalse(db.add_dictionary_word("Large v3 Turbo -> Large V3 Turbo", category="auto"))
            self.assertFalse(db.add_dictionary_word("Git Hub -> GitHub", category="auto"))
            self.assertTrue(db.add_dictionary_word("grok api -> Groq API", category="auto"))
            # The user's own manual entry is never second-guessed.
            self.assertTrue(db.add_dictionary_word("Large v3 Turbo -> Large V3 Turbo", category="manual"))


class TestGroqModelFallback(unittest.TestCase):
    def _wav(self, tmp):
        import numpy as np

        from cadence.core import audio

        path = Path(tmp) / "a.wav"
        audio.save_pcm16_wav(path, (np.random.default_rng(3).standard_normal(16000) * 3000).astype(np.int16))
        return path

    def test_a_rate_limited_model_hands_over_to_the_other_groq_model_then_local(self) -> None:
        import tempfile

        from cadence.core.transcriber import Transcriber, TranscriberError

        calls: list[str] = []

        def fake(path, **kw):
            calls.append(kw["model"])
            if kw["model"] == "whisper-large-v3":
                raise TranscriberError("ASR network error: Client error '429 Too Many Requests'")
            return "hello from turbo"

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(Transcriber, "_transcribe_http", side_effect=fake):
            t = Transcriber()
            settings = {"asr_provider": "auto", "llm_api_key": "gsk", "llm_base_url": "https://api.groq.com/openai/v1",
                        "asr_cloud_model": "whisper-large-v3"}
            self.assertEqual(t.transcribe(self._wav(tmp), settings), "hello from turbo")
            self.assertEqual(calls, ["whisper-large-v3", "whisper-large-v3-turbo"])
            calls.clear()
            t.transcribe(self._wav(tmp), settings)  # the blocked model is not asked again right away
            self.assertEqual(calls, ["whisper-large-v3-turbo"])


class TestLightGuard(unittest.TestCase):
    def test_guard_accepts_punctuation_and_filler_changes(self) -> None:
        self.assertTrue(light_output_is_safe("Send it to Jane.", "send it to Jane"))

    def test_guard_rejects_paraphrase(self) -> None:
        self.assertFalse(light_output_is_safe("Please forward it to Jane.", "Send it to Jane."))

    def test_guard_rejects_reordering(self) -> None:
        self.assertFalse(light_output_is_safe("Jane send it to.", "Send it to Jane."))

    def test_guard_accepts_sound_alike_known_terms(self) -> None:
        terms = ["Cadence", "Wispr Flow", "Parakeet"]
        self.assertTrue(light_output_is_safe(
            "So the Cadence app is working, but not as good as Wispr Flow.",
            "So the character. Adence app is working but not as good as WSPR flow.", terms,
        ))
        self.assertTrue(light_output_is_safe("The Parakeet model is slow.", "The padakeeth model is slow.", terms))

    def test_guard_rejects_unknown_or_unrelated_swaps(self) -> None:
        # Known term, but nothing in the audio sounds like it.
        self.assertFalse(light_output_is_safe("Send it to Cadence.", "Send it to Jane.", ["Cadence"]))
        # Sound-alike, but not a known term.
        self.assertFalse(light_output_is_safe("The parrot model is slow.", "The padakeeth model is slow."))

    def test_guard_rejects_dropped_negation_and_big_deletions(self) -> None:
        self.assertFalse(light_output_is_safe("It is working.", "It is not working."))
        base = "We should meet tomorrow office review design team deadline friday budget."
        self.assertFalse(light_output_is_safe("We should meet tomorrow.", base))

    def test_guard_accepts_rambling_self_correction_collapsed_to_a_connector(self) -> None:
        # Real user dictation: repeated restatements + stutters ("can't can't", "also also")
        # collapsed by the LLM into one clean sentence; Groq's curly apostrophes/quotes must
        # not be mistaken for new words either. ``baseline`` is light_clean's own output, the
        # same text the production guard always compares against (never the raw transcript).
        raw = (
            "I think so it's good but I don't think so it's very very good. Can we check it "
            "again this was the transcription done by the cadence only and as you have "
            "written in 1 2 3 4 can't can't this cadence cannot also also cannot understand "
            "that that basically how whisper flow does if I'm talking about a very very Also "
            "aside this what do you think compare to the Wispr flow what is this accuracy is "
            "can you give me the rating out of 10 or can you give me the percentage out of "
            "100% how much good is this compare to Wispr flow."
        )
        baseline = light_clean(raw)
        llm_output = (
            "I think it\u2019s good but not very, very good. Can we check it again? This was the "
            "transcription done by Cadence only, and as you have written in 1 2 3 4, Cadence "
            "cannot understand that basically how Wispr Flow does. Also, what do you think "
            "compared to the Wispr Flow? What is the accuracy? Can you give me the rating out "
            "of 10 or the percentage out of 100 how good this is compared to Wispr Flow."
        )
        self.assertTrue(light_output_is_safe(llm_output, baseline))

    def test_guard_still_rejects_real_word_choice_changes_in_long_text(self) -> None:
        # The same long-dictation path, but this time the LLM swapped "mostly do" for "usually
        # have" — genuine rewording, not filler trimming — which must still fall back to Light.
        raw = (
            "Do you think we can match the 90% quality still? Do you think is this possible "
            "still? Can we match the whisper flow quality 90% because as you have seen because "
            "as my main reason to build is because I speak too much and mostly I do longer I "
            "don't want to miss any of the words."
        )
        baseline = light_clean(raw)
        llm_output = (
            "Do you think we can match the 90% quality still? Can we match the Wispr Flow "
            "quality 90%? My main reason to build is because I speak too much and usually have "
            "longer phrases. I don\u2019t want to miss any words."
        )
        self.assertFalse(light_output_is_safe(llm_output, baseline))

    def test_relevant_terms_finds_misheard_names(self) -> None:
        from cadence.core.database import starter_terms
        from cadence.core.cleaner import relevant_terms

        terms = relevant_terms("the character. Adence app versus WSPR flow and padakeeth", starter_terms())
        for expected in ("Cadence", "Wispr Flow", "Parakeet"):
            self.assertIn(expected, terms)
        started = time.perf_counter()
        relevant_terms(" ".join(["working on the new design with the team today"] * 30), starter_terms())
        self.assertLess(time.perf_counter() - started, 0.15)

    def test_light_llm_fix_reaches_output_with_paragraphs(self) -> None:
        from cadence.core.database import starter_terms

        reply = (
            '{"cleaned_text": "So the Cadence app is working.\\n\\nBut not as good as Wispr Flow.",'
            ' "new_terms": [], "uncertain_terms": []}'
        )
        cleaner = TranscriptCleaner()
        try:
            with mock.patch.object(cleaner, "_complete", return_value=reply) as complete:
                result = cleaner.clean(
                    "so the character. Adence app is working but not as good as WSPR flow",
                    dictionary_words=starter_terms(),
                    target_app="",
                    settings=_settings(enable_llm_cleanup="true", llm_api_key="test"),
                )
        finally:
            cleaner.close()
        self.assertEqual(result.provider, "groq")
        self.assertEqual(result.cleaned_text, "So the Cadence app is working.\n\nBut not as good as Wispr Flow.")
        prompt = complete.call_args.args[2]
        self.assertIn("Wispr Flow", prompt)
        self.assertLess(len(prompt), 1500)  # only relevant terms, not the whole dictionary

    def test_groq_keeps_saved_model_and_replaces_retired_ones(self) -> None:
        cleaner = TranscriptCleaner()
        cleaner._groq_available = {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"}
        cleaner._fast_groq_model = "openai/gpt-oss-120b"
        try:
            self.assertEqual(cleaner._groq_model("openai/gpt-oss-20b"), "openai/gpt-oss-20b")  # saved choice kept
            self.assertEqual(cleaner._groq_model("llama-3.3-70b-versatile"), "openai/gpt-oss-120b")  # retired -> best listed
            self.assertEqual(cleaner._groq_model("retired-model"), "openai/gpt-oss-120b")
        finally:
            cleaner.close()


class TestCtrlAltShortcut(unittest.TestCase):
    def _others(self) -> dict[str, str]:
        return {
            "hotkey_hold": "ctrl+shift+space",
            "hotkey_toggle": "ctrl+2",
            "hotkey_cancel": "esc",
            "hotkey_copy_last": "ctrl+shift+f9",
            "hotkey_open_app": "ctrl+shift+f10",
        }

    def test_ctrl_alt_c_is_valid(self) -> None:
        self.assertIsNone(validate_shortcut("hotkey_copy_last", "ctrl+alt+c", self._others()))
        self.assertEqual(normalize_shortcut("ctrl+alt+c"), "ctrl+alt+c")
        binding = parse_hotkey("ctrl+alt+c")
        self.assertIsNotNone(binding)
        assert binding is not None
        self.assertTrue(binding.matches({"ctrl", "alt"}, 0x43))

    def test_altgr_group_switch_records_ctrl_alt(self) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        from cadence.ui.widgets import ShortcutRecorderButton

        event = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_C,
            Qt.KeyboardModifier.GroupSwitchModifier,
            "c",
        )
        self.assertEqual(ShortcutRecorderButton._modifier_parts(event), ["ctrl", "alt"])

        plain = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_C,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
            "c",
        )
        self.assertEqual(ShortcutRecorderButton._modifier_parts(plain), ["ctrl", "alt"])


if __name__ == "__main__":
    unittest.main()
