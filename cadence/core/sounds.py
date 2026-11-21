"""Cadence sound cues and local dictation audio playback.

Cues are pre-rendered once as 44.1 kHz / 16-bit PCM WAV byte buffers and played
through Win32 ``winsound`` with ``SND_MEMORY | SND_ASYNC``. Module-level bytes
keep the buffers alive for the full duration of playback.
"""

from __future__ import annotations

import io
import threading
import wave
from pathlib import Path

import numpy as np

try:  # pragma: no cover - Windows only
    import winsound
except ImportError:  # pragma: no cover - non-Windows test hosts
    winsound = None

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional in headless test environments
    sd = None


SAMPLE_RATE = 44100
VOLUME = 0.68  # ~0.68 peak — clearly audible, still clean and non-clipping

_LOCK = threading.Lock()
_playing_path: str | None = None
# Timers keep themselves alive and reset the ▶/■ state when a WAV ends.
_PLAY_TIMERS: set[threading.Timer] = set()


def _sine_envelope_tone(
    freq_start: float,
    freq_end: float,
    duration_ms: int,
    volume: float = VOLUME,
) -> np.ndarray:
    """Generate a sine wave with linear frequency sweep and raised-cosine envelope."""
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
    """Encode float audio as a 44.1 kHz mono 16-bit PCM WAV byte buffer."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32) * 32767.0, -32768, 32767)
    pcm = pcm.astype("<i2", copy=False).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return buffer.getvalue()


# Persistent buffers — never garbage-collected mid-playback.
_START_WAV: bytes = wav_bytes(_sine_envelope_tone(520, 680, 140))
_DONE_WAV: bytes = wav_bytes(_sine_envelope_tone(660, 880, 120))
_CANCEL_WAV: bytes = wav_bytes(_sine_envelope_tone(320, 320, 80))


def _play_cue(data: bytes, fallback: np.ndarray) -> None:
    if winsound is not None:
        try:
            winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_ASYNC)
            return
        except Exception:
            pass
    if sd is not None:

        def _fallback() -> None:
            try:
                sd.play(fallback, SAMPLE_RATE)
                sd.wait()
            except Exception:
                pass

        threading.Thread(target=_fallback, daemon=True).start()


def play_start_listening() -> None:
    """Soft rising two-note pop."""
    _play_cue(_START_WAV, _sine_envelope_tone(520, 680, 140))


def play_done_pasted() -> None:
    """Crisp subtle warm chime."""
    _play_cue(_DONE_WAV, _sine_envelope_tone(660, 880, 120))


def play_cancel_error() -> None:
    """Soft muted low tap."""
    _play_cue(_CANCEL_WAV, _sine_envelope_tone(320, 320, 80))


def play_test() -> None:
    """Play all three cues off the GUI thread for the Settings test button."""

    def _sequence() -> None:
        import time

        play_start_listening()
        time.sleep(0.2)
        play_done_pasted()
        time.sleep(0.2)
        play_cancel_error()

    threading.Thread(target=_sequence, daemon=True).start()


# ----------------------------------------------------------------------
# Saved dictation audio playback (▶ / ■ on feed cards)
# ----------------------------------------------------------------------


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
    """Purge any in-flight playback immediately."""
    global _playing_path
    with _LOCK:
        _playing_path = None
    if winsound is not None:
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
    if sd is not None:
        try:
            sd.stop()
        except Exception:
            pass


def play_wav_file(audio_path: str | Path) -> bool:
    """Play a saved local WAV. Returns False when the file is missing/purged."""
    global _playing_path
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
    if sd is not None:
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                rate = wf.getframerate()
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            sd.play(data, rate)
            with _LOCK:
                _playing_path = str(path)
            _clear_playback_after(str(path), duration + 0.1)
            return True
        except Exception:
            return False
    return False
