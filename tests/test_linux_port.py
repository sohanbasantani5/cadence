"""Linux Mint / Ubuntu (X11) port tests, mocked so they also run on Windows.

Covers: XDG data paths, .desktop autostart create/remove, no ``windll`` /
``winsound`` / ``winreg`` crashes off Windows, Linux mic enumeration and the
meeting-recorder fallback to mic-only when no loopback/monitor source exists.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cadence import config
from cadence.core import sounds, startup_registry
from cadence.ui import pill


class TestLinuxPaths(unittest.TestCase):
    def test_xdg_data_home_is_used_on_linux(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {"XDG_DATA_HOME": str(Path(tmp) / "share")}
            with mock.patch("sys.platform", "linux"), mock.patch.dict(os.environ, env):
                app_dir = config.get_app_data_dir()
                self.assertEqual(app_dir, Path(tmp) / "share" / "Cadence")
                self.assertTrue(app_dir.is_dir())

    def test_default_xdg_path_without_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            environ = {k: v for k, v in os.environ.items() if k != "XDG_DATA_HOME"}
            with mock.patch("sys.platform", "linux"), \
                    mock.patch.dict(os.environ, environ, clear=True), mock.patch.object(Path, "home", return_value=home):
                self.assertEqual(config.get_app_data_dir(), home / ".local" / "share" / "Cadence")


class TestLinuxAutostart(unittest.TestCase):
    def test_autostart_desktop_create_and_remove(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("sys.platform", "linux"), \
                    mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}):
                desktop = Path(tmp) / "autostart" / "cadence.desktop"
                self.assertFalse(startup_registry.is_startup_enabled())
                self.assertTrue(startup_registry.set_startup_enabled(True))
                self.assertTrue(desktop.is_file())
                text = desktop.read_text(encoding="utf-8")
                self.assertIn("[Desktop Entry]", text)
                self.assertIn("Name=Cadence", text)
                self.assertIn("Exec=", text)
                self.assertIn("Terminal=false", text)
                self.assertTrue(startup_registry.is_startup_enabled())
                self.assertEqual(startup_registry.get_startup_command(), str(desktop))

                self.assertTrue(startup_registry.set_startup_enabled(False))
                self.assertFalse(desktop.exists())
                self.assertFalse(startup_registry.is_startup_enabled())


class TestNoWindowsOnlyCrashes(unittest.TestCase):
    def test_pill_noactivate_is_a_noop_off_windows(self) -> None:
        with mock.patch("sys.platform", "linux"):
            # Must not touch ctypes.windll / winId at all.
            pill._set_noactivate(SimpleNamespace(), True)
            pill._set_noactivate(SimpleNamespace(), False)

    def test_pill_mouse_activate_reply_is_windows_only(self) -> None:
        self.assertEqual(pill.mouse_activate_reply(pill.WM_MOUSEACTIVATE), pill.MA_NOACTIVATE)
        self.assertIsNone(pill.mouse_activate_reply(0x0100))

    def test_sound_cue_without_winsound(self) -> None:
        with mock.patch.object(sounds, "winsound", None), \
                mock.patch.object(sounds, "sd", None), \
                mock.patch.object(sounds, "_posix_player_cmd", return_value=None), \
                mock.patch("sys.platform", "linux"):
            # Must not raise even though no player and no sounddevice exist.
            sounds._play_cue("unit", sounds._START_WAV, np.zeros(32, dtype=np.float32))

    def test_no_winsound_import_on_linux(self) -> None:
        # sounds.py guards ``import winsound`` in try/except ImportError.
        self.assertTrue(hasattr(sounds, "winsound"))


class _FakeInputStream:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class TestLinuxAudio(unittest.TestCase):
    MIC = {"name": "Built-in Mic", "max_input_channels": 1, "max_output_channels": 0,
           "hostapi": 0, "default_samplerate": 48000.0}
    MONITOR = {"name": "Monitor of Speakers", "max_input_channels": 2, "max_output_channels": 0,
               "hostapi": 0, "default_samplerate": 48000.0}

    def _fake_sd(self, devices):
        def query_devices(device=None, kind=None):
            if device is None and kind is None:
                return list(devices)
            if isinstance(device, int):
                return devices[device]
            return devices[0]

        return SimpleNamespace(
            query_devices=query_devices,
            query_hostapis=lambda: [{"name": "PulseAudio"}],
            InputStream=_FakeInputStream,
            _terminate=lambda: None,
            _initialize=lambda: None,
        )

    def test_list_input_devices_excludes_monitors_on_linux(self) -> None:
        from cadence.core import audio

        fake = self._fake_sd([self.MIC, self.MONITOR])
        with mock.patch.object(audio, "sd", fake), mock.patch("sys.platform", "linux"):
            devices = audio.AudioRecorder.list_input_devices()
        names = [name for _, name in devices]
        self.assertIn("Built-in Mic", names)
        self.assertNotIn("Monitor of Speakers", names)

    def test_meeting_recorder_falls_back_to_mic_only(self) -> None:
        from cadence.core import meeting_recorder

        fake = self._fake_sd([self.MIC])  # no monitor/loopback source at all
        with tempfile.TemporaryDirectory() as tmp:
            rec = meeting_recorder.MeetingRecorder(1, meetings_root=Path(tmp))
            with mock.patch.object(meeting_recorder, "sd", fake), mock.patch("sys.platform", "linux"):
                self.assertIsNone(rec.detect_loopback())
                rec.start()
                self.assertFalse(rec.loopback_active)
                self.assertIn("microphone only", rec.status_note)
                rec.stop()


if __name__ == "__main__":
    unittest.main()
