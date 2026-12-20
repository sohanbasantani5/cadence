"""CPU-light audio DSP in pure numpy (no scipy): capture resampling + pre-ASR cleanup.

* ``StreamResampler``: stateful anti-aliased resampler so the mic can record at its
  native rate (48 / 44.1 kHz, 8 kHz Bluetooth...) while the rest of Cadence sees 16 kHz.
* ``preprocess_for_asr``: 85 Hz high-pass + gentle spectral noise gate (one STFT pass),
  silence trimming, and soft-voice loudness normalization.
"""

from __future__ import annotations

import numpy as np

TARGET_RATE = 16000
# Shortest clip worth transcribing: single words ("Figma", "Yes") are ~0.3-0.6 s. Shorter
# than this is a key tap, not speech.
MIN_CLIP_SECONDS = 0.25
# Silence kept on both sides of speech when trimming, so slow, deliberate speech never
# loses the start of a word or its tail.
SPEECH_PAD_MS = 280
# Local Parakeet decodes very short clips better with some context around the word.
MIN_LOCAL_CONTEXT_SECONDS = 0.8


# ----------------------------------------------------------------------
# Streaming resampler (audio callback thread)
# ----------------------------------------------------------------------


def _lowpass_taps(cutoff: float, taps: int = 63) -> np.ndarray:
    """Windowed-sinc low-pass FIR; ``cutoff`` in cycles/sample (Nyquist = 0.5)."""
    n = np.arange(taps) - (taps - 1) / 2.0
    h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


def _to_int16(x: np.ndarray) -> np.ndarray:
    if np.issubdtype(x.dtype, np.floating):
        return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    return np.clip(x, -32768, 32767).astype(np.int16)


class StreamResampler:
    """Resample consecutive int16 blocks from ``src_rate`` to ``dst_rate`` without seams.

    Down-sampling runs an anti-alias FIR first, then linear interpolation at a running
    fractional phase, so block boundaries never click or drift.
    """

    def __init__(self, src_rate: int, dst_rate: int = TARGET_RATE) -> None:
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.passthrough = self.src_rate == self.dst_rate
        self._step = self.src_rate / self.dst_rate  # input samples per output sample
        self._taps = (
            _lowpass_taps(0.46 * self.dst_rate / self.src_rate) if self.src_rate > self.dst_rate else None
        )
        self._hist = np.zeros(len(self._taps) - 1 if self._taps is not None else 0, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._pos = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        """Feed one mono block (int16 or float); returns int16 samples at ``dst_rate``."""
        x = np.asarray(block).reshape(-1)
        if self.passthrough:
            return x.astype(np.int16) if x.dtype == np.int16 else _to_int16(x)
        xf = x.astype(np.float32)
        if self._taps is not None:
            padded = np.concatenate((self._hist, xf))
            self._hist = padded[-len(self._hist):]
            xf = np.convolve(padded, self._taps, mode="valid").astype(np.float32)
        buf = np.concatenate((self._buf, xf))
        last = len(buf) - 1  # interpolation needs index i and i + 1
        if last <= self._pos:
            self._buf = buf
            return np.zeros(0, dtype=np.int16)
        count = int(np.floor((last - self._pos) / self._step)) + 1
        positions = self._pos + self._step * np.arange(count)
        positions = positions[positions < last]
        out = np.interp(positions, np.arange(len(buf)), buf)
        next_pos = self._pos + self._step * len(positions)
        # Never drop past the buffer end: the leftover phase must carry into the next block.
        drop = min(int(np.floor(next_pos)), len(buf))
        self._buf = buf[drop:]
        self._pos = next_pos - drop
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def resample(samples: np.ndarray, src_rate: int, dst_rate: int = TARGET_RATE) -> np.ndarray:
    """One-shot resample of a whole int16 array (e.g. a WAV recorded at another rate)."""
    return StreamResampler(src_rate, dst_rate).process(samples)


# ----------------------------------------------------------------------
# Pre-ASR cleanup (worker threads, one utterance or chunk at a time)
# ----------------------------------------------------------------------

_FRAME = 512  # 32 ms at 16 kHz
_HOP = 256


def _window() -> np.ndarray:
    return np.hanning(_FRAME).astype(np.float32)


def _stft(x: np.ndarray) -> tuple[np.ndarray, int]:
    half = _FRAME // 2
    body = len(x) + 2 * half
    pad = (-(body - _FRAME)) % _HOP
    padded = np.concatenate((np.zeros(half, np.float32), x, np.zeros(half + pad, np.float32)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, _FRAME)[::_HOP]
    return np.fft.rfft(frames * _window(), axis=1), len(padded)


def _istft(spec: np.ndarray, length: int, out_len: int) -> np.ndarray:
    window = _window()
    frames = np.fft.irfft(spec, n=_FRAME, axis=1).astype(np.float32) * window
    out = np.zeros(length, np.float32)
    norm = np.zeros(length, np.float32)
    for i, frame in enumerate(frames):  # ~62 frames/second of audio: cheap
        start = i * _HOP
        out[start:start + _FRAME] += frame
        norm[start:start + _FRAME] += window * window
    out /= np.maximum(norm, 1e-6)
    return out[_FRAME // 2:_FRAME // 2 + out_len]


def highpass(x: np.ndarray, rate: int = TARGET_RATE, cutoff_hz: float = 85.0) -> np.ndarray:
    """Sharp high-pass via one full-length FFT (sub-Hz resolution, ~50 ms for 60 s of audio).

    A raised-cosine ramp from 0.7x to 1.0x of the cutoff avoids ringing; desk thumps, fan
    rumble and 50/60 Hz mains hum sit below it, the voice fundamental sits above.
    """
    if x.size < 64:
        return x
    spec = np.fft.rfft(x.astype(np.float32))
    freqs = np.fft.rfftfreq(x.size, 1.0 / rate)
    lo = cutoff_hz * 0.7
    ramp = np.clip((freqs - lo) / (cutoff_hz - lo), 0.0, 1.0)
    spec *= (0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32)
    return np.fft.irfft(spec, n=x.size).astype(np.float32)


def denoise_and_highpass(
    x: np.ndarray,
    rate: int = TARGET_RATE,
    *,
    highpass_hz: float = 85.0,
    floor_gain: float = 0.3,
) -> np.ndarray:
    """85 Hz high-pass + gentle spectral noise gate in a single STFT pass.

    The per-bin noise floor is the 15th-percentile magnitude across frames, so steady
    fans, hum and room tone are pushed down while speech harmonics pass. ``floor_gain``
    caps the cut at about -10 dB, because deep gating causes artifacts that hurt ASR.
    """
    if x.size < _FRAME:
        return x
    x = highpass(x, rate, highpass_hz)
    spec, length = _stft(x)
    mag = np.abs(spec)
    gain = np.ones(mag.shape, dtype=np.float32)
    energy = np.mean(mag * mag, axis=1)
    # Learn the noise only from real pauses: the quietest frames, and only when the clip
    # has them (>10 dB between quiet and loud frames). A clip that is all speech, or a held
    # vowel, has no pauses and is left untouched instead of being mistaken for noise.
    if len(mag) >= 20:
        lo, hi = np.percentile(energy, 10), np.percentile(energy, 90)
        if hi > lo * 10.0:
            quiet = energy <= np.percentile(energy, 15)
            noise = mag[quiet].mean(axis=0, keepdims=True)
            snr = mag / np.maximum(noise, 1e-9)
            gain = np.clip((snr - 1.5) / 2.5, floor_gain, 1.0).astype(np.float32)  # unity at 4x
            # Smooth the mask over time so the gate never flutters.
            gain[1:-1] = 0.25 * gain[:-2] + 0.5 * gain[1:-1] + 0.25 * gain[2:]
    return _istft(spec * gain, length, len(x))


def _frame_rms(x: np.ndarray, frame: int) -> np.ndarray:
    count = x.size // frame
    return np.sqrt(np.mean(x[: count * frame].reshape(count, frame) ** 2, axis=1) + 1e-12)


def trim_silence(x: np.ndarray, rate: int = TARGET_RATE, pad_ms: int = SPEECH_PAD_MS) -> np.ndarray:
    """Drop only leading/trailing silence (never pauses inside speech), keeping 280 ms around it.

    The threshold is deliberately permissive (2.5x the clip's own room tone, floor -62 dBFS)
    so very soft, slow starts and endings count as speech instead of being trimmed away.
    """
    frame = int(rate * 0.02)
    if x.size < frame * 5:
        return x
    energy = _frame_rms(x, frame)
    threshold = max(float(np.percentile(energy, 10)) * 2.5, 10 ** (-62 / 20))
    voiced = np.flatnonzero(energy > threshold)
    if voiced.size == 0:
        return x
    pad = int(rate * pad_ms / 1000)
    start = max(0, int(voiced[0]) * frame - pad)
    end = min(x.size, (int(voiced[-1]) + 1) * frame + pad)
    return x[start:end]


def soft_voice_gain(
    x: np.ndarray,
    rate: int = TARGET_RATE,
    *,
    target_dbfs: float = -20.0,
    max_gain_db: float = 26.0,
) -> np.ndarray:
    """Loudness-normalize speech (not peaks) so quiet, slow talkers come through clearly.

    Speech level is the RMS of the loudest 30 % of 20 ms frames, so one cough or desk tap
    can't hold the gain down. Boosts up to +26 dB, then a soft tanh limiter (no clipping).
    """
    frame = int(rate * 0.02)
    y = x.astype(np.float32)
    if y.size < frame:
        return y
    energy = np.sort(_frame_rms(y, frame))
    loud = energy[int(len(energy) * 0.7):]
    speech_rms = float(np.sqrt(np.mean(loud ** 2))) if loud.size else 0.0
    if speech_rms < 1e-5:
        return y  # digital silence: nothing to boost
    gain = min(10 ** (target_dbfs / 20) / speech_rms, 10 ** (max_gain_db / 20))
    y = y * gain
    knee = 0.85
    over = np.abs(y) > knee
    y[over] = np.sign(y[over]) * (knee + (1 - knee) * np.tanh((np.abs(y[over]) - knee) / (1 - knee)))
    return y


def pad_for_local(x: np.ndarray, rate: int = TARGET_RATE) -> np.ndarray:
    """Centre very short clips in silence so a lone word has context for the local decoder."""
    need = int(rate * MIN_LOCAL_CONTEXT_SECONDS) - x.size
    if need <= 0:
        return x
    return np.pad(x, (need // 2, need - need // 2))


def preprocess_for_asr(samples: np.ndarray, rate: int = TARGET_RATE, *, trim: bool = True) -> np.ndarray:
    """Full chain to float32 [-1, 1]: high-pass + noise gate -> trim -> soft-voice gain."""
    x = np.asarray(samples).reshape(-1)
    x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
    if x.size == 0:
        return x
    x = denoise_and_highpass(x, rate)
    if trim:
        x = trim_silence(x, rate)
    return soft_voice_gain(x, rate)


def meter_level(block: np.ndarray) -> float:
    """0..1 bar height for the pill: dB scale + sqrt curve so soft speech still moves."""
    x = np.asarray(block).reshape(-1)
    xf = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
    if xf.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(xf * xf) + 1e-12))
    db = 20.0 * np.log10(rms)
    # -60 dBFS (room) .. -12 dBFS (loud speech) -> 0..1, sqrt lifts the quiet end.
    return float(np.sqrt(np.clip((db + 60.0) / 48.0, 0.0, 1.0)))
