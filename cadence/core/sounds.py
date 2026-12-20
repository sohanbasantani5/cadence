"""Cross-platform sound cues and saved dictation audio playback (Windows winsound, macOS afplay, Linux paplay/aplay)."""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

try:  # pragma: no cover - Windows only
    import winsound
except ImportError:  # pragma: no cover - non-Windows hosts
    winsound = None

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional in headless test environments
    sd = None


SAMPLE_RATE = 44100
VOLUME = 0.68

_LOCK = threading.Lock()
_playing_path: str | None = None
_active_proc: subprocess.Popen | None = None
_PLAY_TIMERS: set[threading.Timer] = set()
_CUE_FILES: dict[str, Path] = {}


def _sine_envelope_tone(
    freq_start: float,
    freq_end: float,
    duration_ms: int,
    volume: float = VOLUME,
) -> np.ndarray:
    n_samples = int(SAMPLE_RATE * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, dtype=np.float32)
    freq = freq_start + (freq_end - freq_start) * t / (duration_ms / 1000)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    wave_data = np.sin(phase)

    attack = int(0.01 * SAMPLE_RATE)
    decay = int(0.03 * SAMPLE_RATE)
    envelope = np.ones(n_samples, dtype=np.float32)
    if attack > 0:
        envelope[:attack] = (1 - np.cos(np.pi * np.arange(attack) / attack)) / 2
    if decay > 0:
        envelope[-decay:] = (1 + np.cos(np.pi * np.arange(decay) / decay)) / 2
    return (wave_data * envelope * volume).astype(np.float32)


def wav_bytes(audio: np.ndarray) -> bytes:
    pcm = np.clip(np.asarray(audio, dtype=np.float32) * 32767.0, -32768, 32767)
    pcm = pcm.astype("<i2", copy=False).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return buffer.getvalue()


_START_WAV: bytes = wav_bytes(_sine_envelope_tone(520, 680, 140))
_DONE_WAV: bytes = wav_bytes(_sine_envelope_tone(660, 880, 120))
_CANCEL_WAV: bytes = wav_bytes(_sine_envelope_tone(320, 320, 80))


def _ensure_cue_file(name: str, data: bytes) -> Path:
    path = _CUE_FILES.get(name)
    if path and path.exists():
        return path
    cue_dir = Path(tempfile.gettempdir()) / "cadence_cues"
    cue_dir.mkdir(parents=True, exist_ok=True)
    path = cue_dir / f"{name}.wav"
    if not path.exists():
        path.write_bytes(data)
    _CUE_FILES[name] = path
    return path


def _posix_player_cmd(wav_path: Path) -> list[str] | None:
    if sys.platform == "darwin" and shutil.which("afplay"):
        return ["afplay", str(wav_path)]
    if sys.platform.startswith("linux"):
        if shutil.which("paplay"):
            return ["paplay", str(wav_path)]
        if shutil.which("aplay"):
            return ["aplay", "-q", str(wav_path)]
    return None


_SD_LOCK = threading.Lock()
# Set at interpreter exit: a cue thread must never open a PortAudio stream during shutdown.
_SHUTTING_DOWN = False


def _mark_shutdown() -> None:
    global _SHUTTING_DOWN
    _SHUTTING_DOWN = True


import atexit as _atexit  # noqa: E402
_atexit.register(_mark_shutdown)


def _play_cue(name: str, data: bytes, fallback: np.ndarray) -> None:
    if winsound is not None:
        try:
            winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_ASYNC)
            return
        except Exception:
            pass
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        try:
            cue_file = _ensure_cue_file(name, data)
            cmd = _posix_player_cmd(cue_file)
            if cmd:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
        except Exception:
            pass
    if sd is not None:
        def _fallback() -> None:
            # PortAudio is not thread-safe: one sounddevice call at a time, and never during exit.
            if _SHUTTING_DOWN:
                return
            try:
                with _SD_LOCK:
                    sd.play(fallback, SAMPLE_RATE)
                sd.wait()
            except Exception:
                pass

        threading.Thread(target=_fallback, daemon=True).start()


def play_start_listening() -> None:
    _play_cue("start", _START_WAV, _sine_envelope_tone(520, 680, 140))


def play_done_pasted() -> None:
    _play_cue("done", _DONE_WAV, _sine_envelope_tone(660, 880, 120))


def play_cancel_error() -> None:
    _play_cue("cancel", _CANCEL_WAV, _sine_envelope_tone(320, 320, 80))


def play_test() -> None:
    def _sequence() -> None:
        import time

        play_start_listening()
        time.sleep(0.2)
        play_done_pasted()
        time.sleep(0.2)
        play_cancel_error()

    threading.Thread(target=_sequence, daemon=True).start()


def _clear_playback_after(path: str, delay: float) -> None:
    def _clear() -> None:
        global _playing_path
        with _LOCK:
            if _playing_path == path:
                _playing_path = None
        _PLAY_TIMERS.discard(timer)

    timer = threading.Timer(max(0.05, delay), _clear)
    timer.daemon = True
    _PLAY_TIMERS.add(timer)
    timer.start()


def is_playing(audio_path: str) -> bool:
    with _LOCK:
        return _playing_path == str(audio_path)


def stop_wav_file() -> None:
    global _playing_path, _active_proc
    with _LOCK:
        _playing_path = None
        proc = _active_proc
        _active_proc = None
    if proc is not None:
        try:
            proc.terminate()
        except Exception:
            pass
    if winsound is not None:
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
    if sd is not None:
        try:
            with _SD_LOCK:
                sd.stop()
        except Exception:
            pass


def play_wav_file(audio_path: str | Path) -> bool:
    global _playing_path, _active_proc
    path = Path(audio_path)
    if not path.is_file():
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            duration = wf.getnframes() / float(wf.getframerate() or SAMPLE_RATE)
    except Exception:
        duration = 0.0
    stop_wav_file()
    if winsound is not None:
        try:
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            with _LOCK:
                _playing_path = str(path)
            _clear_playback_after(str(path), duration + 0.1)
            return True
        except Exception:
            pass
    cmd = _posix_player_cmd(path)
    if cmd:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with _LOCK:
                _active_proc = proc
                _playing_path = str(path)
            _clear_playback_after(str(path), duration + 0.1)
            return True
        except Exception:
            pass
    if sd is not None:
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                rate = wf.getframerate()
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            with _SD_LOCK:
                sd.play(data, rate)
            with _LOCK:
                _playing_path = str(path)
            _clear_playback_after(str(path), duration + 0.1)
            return True
        except Exception:
            return False
    return False
