"""Cross-platform tests verifying macOS and Linux Mint adapters without regressing Windows."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from cadence.core.hotkeys import _pynput_key_to_vk, parse_hotkey
from cadence.core.injector import TERMINAL_EXECUTABLES, classify_focus_target
from cadence.core.sounds import _CANCEL_WAV, _DONE_WAV, _START_WAV


class TestCrossPlatform(unittest.TestCase):
    def test_macos_and_linux_hotkey_aliases(self) -> None:
        b_cmd = parse_hotkey("cmd+1")
        self.assertIsNotNone(b_cmd)
        assert b_cmd is not None
        self.assertTrue(b_cmd.matches({"win"}, 0x31))

        b_opt = parse_hotkey("option+2")
        self.assertIsNotNone(b_opt)
        assert b_opt is not None
        self.assertTrue(b_opt.matches({"alt"}, 0x32))

        self.assertEqual(_pynput_key_to_vk(SimpleNamespace(name="esc")), 0x1B)
        self.assertEqual(_pynput_key_to_vk(SimpleNamespace(char="1")), 0x31)

    def test_macos_and_linux_terminals_recognized(self) -> None:
        for term in ("gnome-terminal", "mate-terminal", "konsole", "iTerm2", "Terminal"):
            info = classify_focus_target(term, "Pane")
            self.assertTrue(info.can_paste, term)
            self.assertTrue(info.is_terminal, term)
            self.assertIn(term.lower(), TERMINAL_EXECUTABLES)

    def test_sound_cues_preencoded_wav_bytes(self) -> None:
        for buf in (_START_WAV, _DONE_WAV, _CANCEL_WAV):
            self.assertTrue(buf.startswith(b"RIFF"))
            self.assertGreater(len(buf), 2000)


if __name__ == "__main__":
    unittest.main()
