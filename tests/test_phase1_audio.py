"""Phase 1: native-rate capture + resampling, mic switching, DSP chain, lazy engine startup."""

from __future__ import annotations

import inspect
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

from cadence.core import audio, dsp, hardware
from cadence.core.audio import AudioRecorder, candidate_rates
from cadence.core.database import Database
from cadence.core.transcriber import (
    ENGINE_GROQ,
    ENGINE_LOCAL,
    Transcriber,
    TranscriberError,
    active_engine_label,
    effective_asr_provider,
)


def _db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


# ----------------------------------------------------------------------
# Fake sounddevice: Realtek WASAPI mic that only runs at 48 kHz + a 16 kHz headset
# ----------------------------------------------------------------------


class FakeStream:
    def __init__(self, sd, samplerate, device, blocksize, callback, finished_callback, **_):
        self.sd, self.samplerate, self.device = sd, samplerate, device
        self.blocksize, self.callback, self.finished_callback = blocksize, callback, finished_callback
        self.started = self.closed = False
        sd.streams.append(self)

    def start(self):
        self.started = True

    def feed(self, seconds: float, amplitude: float = 0.3, freq: float = 440.0):
        n = int(self.samplerate * seconds)
        t = np.arange(n) / self.samplerate
        data = (amplitude * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16).reshape(-1, 1)
        for i in range(0, n, self.blocksize):
            self.callback(data[i:i + self.blocksize], len(data[i:i + self.blocksize]), None, None)

    def stop(self):
        self.started = False
        if self.finished_callback:
            self.finished_callback()

    def close(self):
        self.closed = True


class FakeSD:
    def __init__(self):
        self.devices = [
            {"name": "Headset (Stone Beam)", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 16000.0},
            {"name": "Microphone Array (Realtek(R) Audio)", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 48000.0},
        ]
        self.accepted = {0: {16000}, 1: {48000}}
        self.default_input = 1
        self.streams: list[FakeStream] = []
        self.refreshes = 0

    def query_devices(self, device=None, kind=None):
        if device is None and kind is None:
            return self.devices
        idx = self.default_input if device is None else device
        return self.devices[idx]

    def query_hostapis(self):
        return [{"name": "Windows WASAPI"}]

    def check_input_settings(self, device=None, channels=1, dtype="int16", samplerate=None):
        idx = self.default_input if device is None else device
        if samplerate not in self.accepted[idx]:
            raise ValueError("Error opening InputStream: Invalid sample rate [PaErrorCode -9997]")

    def InputStream(self, **kwargs):  # noqa: N802 - mirrors sounddevice
        return FakeStream(self, **kwargs)

    def _terminate(self):
        self.refreshes += 1

    def _initialize(self):
        pass


class RecorderTestBase(unittest.TestCase):
    def setUp(self):
        self.sd = FakeSD()
        patcher = patch.object(audio, "sd", self.sd)
        patcher.start()
        self.addCleanup(patcher.stop)
        audio._open_streams = 0
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._cleanup_tmp)

    def _cleanup_tmp(self):
        # The 48-hour vault writer runs on its own thread; let it finish before deleting.
        for thread in list(threading.enumerate()):
            if thread.name == "CadenceVaultWriter":
                thread.join(timeout=5)
        self._tmp.cleanup()


class TestNativeRateCapture(RecorderTestBase):
    def test_candidate_rate_order(self):
        self.assertEqual(candidate_rates(48000.0), [48000, 44100, 16000])
        self.assertEqual(candidate_rates(44100), [44100, 48000, 16000])
        self.assertEqual(candidate_rates(None), [48000, 44100, 16000])
        self.assertEqual(candidate_rates(8000), [8000, 48000, 44100, 16000])

    def test_48k_only_mic_opens_at_native_rate_and_yields_16k(self):
        rec = AudioRecorder(device_index=1, device_name="Microphone Array (Realtek(R) Audio)")
        rec.start()  # used to fail: "Invalid sample rate" at a hardcoded 16000
        stream = self.sd.streams[-1]
        self.assertEqual(stream.samplerate, 48000)
        self.assertEqual(rec.capture_rate, 48000)
        stream.feed(1.0)
        res = rec.stop_and_save(cache_dir=Path(self._tmp.name))
        self.assertEqual(rec.sample_rate, 16000)
        self.assertAlmostEqual(res.samples.size, 16000, delta=40)
        self.assertTrue(stream.closed)

    def test_native_16k_device_is_passthrough(self):
        rec = AudioRecorder(device_index=0, device_name="Headset (Stone Beam)")
        rec.start()
        self.assertEqual(self.sd.streams[-1].samplerate, 16000)
        self.sd.streams[-1].feed(0.5)
        self.assertEqual(rec.stop_and_save(cache_dir=Path(self._tmp.name)).samples.size, 8000)

    def test_mic_switch_applies_to_active_recording(self):
        rec = AudioRecorder(device_index=0, device_name="Headset (Stone Beam)")
        rec.start()
        first = self.sd.streams[-1]
        first.feed(0.5)
        rec.set_device_index(1, "Microphone Array (Realtek(R) Audio)")
        second = self.sd.streams[-1]
        self.assertIsNot(first, second)
        self.assertTrue(first.closed)
        self.assertEqual(second.samplerate, 48000)
        second.feed(0.5)
        res = rec.stop_and_save(cache_dir=Path(self._tmp.name))
        self.assertAlmostEqual(res.samples.size, 16000, delta=40, msg="both mics' audio kept, all at 16 kHz")
        self.assertEqual(len(self.sd.streams), 2, "intentional switch must not trigger 'mic lost' recovery")

    def test_moved_device_is_found_by_name(self):
        rec = AudioRecorder(device_index=0, device_name="Microphone Array (Realtek(R) Audio)")
        rec.start()  # index 0 is now a different device -> resolved by name to index 1
        self.assertEqual(self.sd.streams[-1].device, 1)
        rec.close()

    def test_unplugged_mic_falls_back_to_default(self):
        rec = AudioRecorder(device_index=7, device_name="USB Mic (unplugged)")
        rec.start()
        self.assertTrue(rec.used_fallback)
        self.assertIsNone(self.sd.streams[-1].device)
        self.assertGreaterEqual(self.sd.refreshes, 1, "device list rescanned before giving up")
        rec.close()

    def test_mic_lost_mid_recording_recovers_on_default(self):
        rec = AudioRecorder(device_index=0, device_name="Headset (Stone Beam)")
        rec.start()
        lost = self.sd.streams[-1]
        lost.finished_callback()  # PortAudio ended the stream by itself (unplug)
        for _ in range(50):
            if len(self.sd.streams) > 1:
                break
            time.sleep(0.02)
        self.assertEqual(len(self.sd.streams), 2)
        self.assertIsNone(self.sd.streams[-1].device)
        rec.close()

    def test_close_stops_stream_for_clean_exit(self):
        rec = AudioRecorder(device_index=1, device_name="Microphone Array (Realtek(R) Audio)")
        rec.start()
        rec.close()
        self.assertTrue(self.sd.streams[-1].closed)
        self.assertFalse(rec.is_recording)
        self.assertEqual(audio._open_streams, 0)

    def test_no_working_mic_raises_clearly(self):
        self.sd.accepted = {0: set(), 1: set()}
        rec = AudioRecorder(device_index=1)
        with self.assertRaisesRegex(RuntimeError, "No working microphone"):
            rec.start()
        self.assertFalse(rec.is_recording)


class TestResampler(unittest.TestCase):
    def test_sine_is_preserved_across_block_sizes(self):
        for src in (48000, 44100, 22050, 8000):
            t = np.arange(src * 2) / src
            sig = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
            for block in (480, 1536, 4410):
                r = dsp.StreamResampler(src)
                out = np.concatenate([r.process(sig[i:i + block]) for i in range(0, len(sig), block)])
                self.assertAlmostEqual(len(out), 32000, delta=3, msg=f"{src}/{block}")
                delay = 31 / src if src > 16000 else 0
                ideal = 0.5 * np.sin(2 * np.pi * 440 * (np.arange(len(out)) / 16000 - delay)) * 32767
                err = np.abs(out[400:-400] - ideal[400:-400]).max() / 32767
                self.assertLess(err, 0.01, f"{src}/{block} err={err}")

    def test_downsampling_rejects_aliases(self):
        src = 48000
        sig = (0.5 * np.sin(2 * np.pi * 10000 * np.arange(src) / src) * 32767).astype(np.int16)
        out = dsp.StreamResampler(src).process(sig)
        self.assertLess(_rms(out[200:-200] / 32767.0), 0.01)


class TestSoftVoicePipeline(unittest.TestCase):
    rate = 16000

    def _speech_like(self, level_db: float, seconds: float = 2.0) -> np.ndarray:
        t = np.arange(int(self.rate * seconds)) / self.rate
        env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))  # syllable-rate envelope
        voice = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180, 360, 540, 900), 1))
        x = voice * env
        return (x / _rms(x) * 10 ** (level_db / 20)).astype(np.float32)

    def test_very_soft_speech_is_raised_toward_target(self):
        quiet = self._speech_like(-48)
        out = dsp.soft_voice_gain(quiet, self.rate)
        self.assertGreater(_db(_rms(out)) - _db(_rms(quiet)), 20, "soft voice must get a big lift")
        self.assertLessEqual(float(np.max(np.abs(out))), 1.0)

    def test_gain_is_capped_so_noise_is_not_blown_up(self):
        faint = self._speech_like(-80)
        out = dsp.soft_voice_gain(faint, self.rate)
        self.assertLessEqual(_db(_rms(out)) - _db(_rms(faint)), 26.5)

    def test_normal_speech_is_not_clipped(self):
        loud = self._speech_like(-6)
        out = dsp.soft_voice_gain(loud, self.rate)
        self.assertLessEqual(float(np.max(np.abs(out))), 1.0)

    def test_silence_is_untouched(self):
        self.assertTrue(np.all(dsp.soft_voice_gain(np.zeros(16000, np.float32), self.rate) == 0))

    def test_highpass_cuts_rumble_keeps_voice(self):
        t = np.arange(self.rate * 2) / self.rate
        hum = (0.3 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
        voice = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        self.assertLess(_db(_rms(dsp.denoise_and_highpass(hum, self.rate)[800:-800])) - _db(_rms(hum)), -20)
        kept = _db(_rms(dsp.denoise_and_highpass(voice, self.rate)[800:-800])) - _db(_rms(voice))
        self.assertGreater(kept, -1.5)

    def test_noise_gate_reduces_room_noise_between_words(self):
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(self.rate * 3) * 0.01).astype(np.float32)
        speech = self._speech_like(-20, 1.0)
        mix = noise.copy()
        mix[self.rate:2 * self.rate] += speech
        out = dsp.denoise_and_highpass(mix, self.rate)
        gap_before, gap_after = _rms(mix[2000:self.rate - 2000]), _rms(out[2000:self.rate - 2000])
        self.assertLess(_db(gap_after) - _db(gap_before), -6, "background noise pushed down")
        self.assertGreater(_db(_rms(out[self.rate:2 * self.rate])) - _db(_rms(mix[self.rate:2 * self.rate])), -3)

    def test_trim_removes_leading_and_trailing_silence(self):
        x = np.zeros(self.rate * 3, np.float32)
        x[self.rate:2 * self.rate] = self._speech_like(-25, 1.0)
        trimmed = dsp.trim_silence(x, self.rate)
        self.assertLess(trimmed.size, self.rate * 1.6)
        self.assertGreater(trimmed.size, self.rate * 0.9)

    def test_full_chain_is_fast(self):
        x = (np.random.default_rng(1).standard_normal(self.rate * 60) * 0.02).astype(np.float32)
        started = time.perf_counter()
        dsp.preprocess_for_asr(x, self.rate)
        self.assertLess(time.perf_counter() - started, 1.5, "60 s of audio must preprocess in well under 1.5 s")

    def test_meter_moves_for_soft_speech(self):
        soft = (self._speech_like(-45, 0.05) * 32767).astype(np.int16)
        self.assertGreater(dsp.meter_level(soft), 0.35)
        self.assertLess(dsp.meter_level(np.zeros(800, np.int16)), 0.05)


class TestEngineSelection(unittest.TestCase):
    def test_groq_first_when_key_configured(self):
        groq = {"asr_provider": "auto", "llm_api_key": "gsk", "llm_base_url": "https://api.groq.com/openai/v1"}
        self.assertEqual(effective_asr_provider(groq), "cloud")
        self.assertEqual(effective_asr_provider({**groq, "asr_provider": "cloud_openai"}), "cloud")
        self.assertIn(ENGINE_GROQ, active_engine_label(groq))
        self.assertIn("whisper-large-v3", active_engine_label({**groq, "asr_cloud_model": "whisper-large-v3"}))

    def test_local_when_no_key_or_local_only(self):
        self.assertEqual(effective_asr_provider({"asr_provider": "auto"}), "local")
        self.assertEqual(effective_asr_provider({"asr_provider": "parakeet_onnx", "llm_api_key": "gsk"}), "local")
        self.assertEqual(active_engine_label({"asr_provider": "auto"}), ENGINE_LOCAL)

    def test_old_local_default_migrates_to_auto_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cadence.db"
            db = Database(path)
            db.set_setting("asr_provider", "parakeet_onnx")
            with db._connect() as conn:
                conn.execute("DELETE FROM settings WHERE key = 'asr_auto_v1'")
            self.assertEqual(Database(path).get_setting("asr_provider"), "auto")
            db.set_setting("asr_provider", "parakeet_onnx")  # a later explicit choice sticks
            self.assertEqual(Database(path).get_setting("asr_provider"), "parakeet_onnx")

    def test_cloud_audio_is_preprocessed_and_engine_recorded(self):
        settings = {"asr_provider": "auto", "llm_api_key": "gsk", "llm_base_url": "https://api.groq.com/openai/v1"}
        sent = {}

        def fake_http(path, **kwargs):
            import wave

            with wave.open(str(path), "rb") as wf:
                sent["rate"] = wf.getframerate()
            return "theek hai"

        t = Transcriber()
        x = (np.sin(2 * np.pi * 300 * np.arange(16000) / 16000) * 0.02).astype(np.float32)  # a soft voice, not silence
        with patch.object(Transcriber, "_transcribe_http", side_effect=fake_http):
            self.assertEqual(t.transcribe_samples(x, 16000, settings), "theek hai")
        self.assertEqual(sent["rate"], 16000)
        self.assertEqual(t.last_engine, ENGINE_GROQ)

    def test_rate_limit_falls_back_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            audio.save_pcm16_wav(wav, (np.random.default_rng(2).standard_normal(16000) * 3000).astype(np.int16))
            t = Transcriber()
            settings = {"asr_provider": "auto", "llm_api_key": "gsk", "parakeet_model_dir": tmp}
            with patch.object(Transcriber, "_transcribe_http", side_effect=TranscriberError("429")), patch.object(
                Transcriber, "_transcribe_parakeet_onnx", return_value="local"
            ):
                self.assertEqual(t.transcribe(wav, settings), "local")
            self.assertIn("fallback", t.last_engine)

    def test_readiness_check_never_imports_onnxruntime(self):
        self.assertNotIn("import onnxruntime", inspect.getsource(hardware.gpu_ready))


class TestLazyStartup(unittest.TestCase):
    def _controller(self, settings: dict[str, str]):
        from cadence.core.controller import CadenceController

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Database(Path(tmp.name) / "cadence.db")
        for key, value in settings.items():
            db.set_setting(key, value)
        with patch("cadence.core.controller.AudioRecorder"), patch("cadence.core.controller.GlobalHotkeyManager"):
            controller = CadenceController(
                db,
                on_pill_state=lambda *a: None,
                on_audio_levels=lambda levels: None,
                on_history_changed=lambda: None,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
            )
        controller.transcriber = MagicMock()
        controller.transcriber.model_loaded = False
        return controller

    def _wait_threads(self):
        for thread in list(threading.enumerate()):
            if thread is not threading.current_thread() and thread.daemon and thread.name.startswith("Thread"):
                thread.join(timeout=2)

    def test_groq_mode_does_not_load_parakeet_at_startup(self):
        c = self._controller({"asr_provider": "auto", "llm_api_key": "gsk", "pill_mode": "dynamic"})
        c.start()
        self._wait_threads()
        c.transcriber.warmup.assert_not_called()

    def test_local_mode_warms_parakeet_in_background(self):
        c = self._controller({"asr_provider": "parakeet_onnx", "pill_mode": "dynamic"})
        started = time.perf_counter()
        with patch.object(c.transcriber, "warmup", side_effect=lambda s: time.sleep(0.5)) as warm:
            c.start()
            self.assertLess(time.perf_counter() - started, 0.3, "start() must not block on the model")
            self._wait_threads()
        warm.assert_called_once()

    def test_live_preview_needs_local_model_even_with_groq(self):
        c = self._controller({"asr_provider": "auto", "llm_api_key": "gsk", "pill_mode": "live_preview"})
        self.assertTrue(c._needs_local_model(c.db.get_all_settings()))

    def test_groq_mode_records_without_local_model(self):
        c = self._controller({"asr_provider": "auto", "llm_api_key": "gsk"})
        states = []
        c.on_pill_state = lambda *a: states.append(a)
        with patch("cadence.core.controller.downloaded_models", return_value=[]), patch(
            "cadence.core.controller.inspect_focused_window", return_value=SimpleNamespace(app_name="x")
        ):
            c.recorder.used_fallback = False
            c._begin_recording("hold")
        self.assertEqual(states[-1][0], "recording")


if __name__ == "__main__":
    unittest.main()
