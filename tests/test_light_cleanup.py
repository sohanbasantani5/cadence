"""Acceptance tests for the instant deterministic Light cleanup engine.

Light mode must be local, instant and conservative: no LLM, no paraphrase, no
guessing misheard words without an explicit correction trigger or dictionary entry.
"""

from __future__ import annotations

import time
import unittest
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
    def test_new_defaults_are_light_and_llm_off(self) -> None:
        self.assertEqual(DEFAULT_SETTINGS["cleanup_level"], "light")
        self.assertEqual(DEFAULT_SETTINGS["enable_llm_cleanup"], "false")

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


class TestLightGuard(unittest.TestCase):
    def test_guard_accepts_punctuation_and_filler_changes(self) -> None:
        self.assertTrue(light_output_is_safe("Send it to Jane.", "send it to Jane"))

    def test_guard_rejects_paraphrase(self) -> None:
        self.assertFalse(light_output_is_safe("Please forward it to Jane.", "Send it to Jane."))

    def test_guard_rejects_reordering(self) -> None:
        self.assertFalse(light_output_is_safe("Jane send it to.", "Send it to Jane."))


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
