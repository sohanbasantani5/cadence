"""Low-latency microphone capture with live 16-bar meter levels and crash-safe WAV persistence."""

from __future__ import annotations

import threading
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from cadence.config import get_audio_cache_dir

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional in headless test environments
    sd = None


def normalize_gain(samples: np.ndarray, target_peak: float = 0.75, max_gain: float = 6.0) -> np.ndarray:
    """Apply gentle RMS/peak normalization so soft speech is clear without over-amplifying noise.

    Args:
        samples: int16 or float32 numpy array (mono, 16 kHz)
        target_peak: Target peak level (0.0-1.0), default 0.75 (~ -2.5 dBFS)
        max_gain: Maximum gain multiplier to prevent background hiss boost, default 6x

    Returns:
        Normalized samples as float32 in [-1.0, 1.0] range
    """
    if samples.size == 0:
        return samples.astype(np.float32)

    # Convert to float32 in [-1.0, 1.0]
    if samples.dtype == np.int16:
        float_samples = samples.astype(np.float32) / 32768.0
    else:
        float_samples = samples.astype(np.float32)

    peak = float(np.max(np.abs(float_samples)))
    if peak <= 1e-6:
        return float_samples  # Silence, nothing to normalize

    # Compute gain to reach target peak, capped at max_gain
    gain = min(target_peak / peak, max_gain)
    normalized = float_samples * gain

    # Safety clip
    return np.clip(normalized, -1.0, 1.0)


def normalize_and_save_wav(samples: np.ndarray, sample_rate: int, out_path: Path) -> None:
    """Normalize gain and save as 16-bit PCM WAV."""
    normalized = normalize_gain(samples)
    # Convert back to int16
    pcm = np.clip(normalized * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


@dataclass
class RecordingResult:
    audio_path: Path
    duration_ms: int
    peak_level: float
    # Raw int16 mono samples are kept in RAM for zero-disk-wait GPU inference.
    samples: np.ndarray | None = None
    # Number of leading samples already handed to background chunk workers.
    chunk_cutoff_samples: int = 0


# Long dictations are transcribed in ~20s slices once past 15s, while the user
# is still speaking. Only the final tail remains when they stop.
CHUNK_SECONDS = 20.0
CHUNK_AFTER_SECONDS = 15.0


class AudioRecorder:
    """Captures 16 kHz mono PCM audio and writes locally immediately on stop/cancel."""

    def __init__(
        self,
        sample_rate: int = 16000,
        device_index: int | None = None,
        on_levels: Callable[[list[float]], None] | None = None,
        on_chunk: Callable[[np.ndarray, int], None] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.device_index = device_index
        self.on_levels = on_levels
        self.on_chunk = on_chunk
        self._lock = threading.Lock()
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._recording = False
        self._started_at: float = 0.0
        self._bar_history = [0.05] * 16
        self._pending_chunk: list[np.ndarray] = []
        self._pending_samples = 0
        self._chunk_index = 0
        self._chunk_cutoff = 0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def elapsed_ms(self) -> int:
        with self._lock:
            if not self._recording:
                return 0
            return int((time.monotonic() - self._started_at) * 1000)

    @staticmethod
    def list_input_devices() -> list[tuple[int, str]]:
        """Return only active WASAPI input devices, excluding virtual/mirror devices."""
        if sd is None:
            return []
        devices: list[tuple[int, str]] = []
        try:
            for idx, dev in enumerate(sd.query_devices()):
                max_in = int(dev.get("max_input_channels", 0))
                if max_in <= 0:
                    continue
                name = str(dev.get("name", f"Device {idx}"))
                hostapi_name = ""
                try:
                    hostapi_idx = int(dev.get("hostapi", -1))
                    if hostapi_idx >= 0:
                        hostapi_info = sd.query_hostapis()[hostapi_idx]
                        hostapi_name = str(hostapi_info.get("name", ""))
                except Exception:
                    pass

                # Only include WASAPI devices on Windows
                if "WASAPI" not in hostapi_name:
                    continue

                # Exclude virtual/mirror devices
                name_lower = name.lower()
                excluded_keywords = [
                    "stereo mix",
                    "pc speaker",
                    "microsoft sound mapper",
                    "primary sound capture",
                    "input ()",
                    "wave mapper",
                    "mme ",
                    "directsound",
                ]
                if any(kw in name_lower for kw in excluded_keywords):
                    continue
                # Exclude @System32\drivers\... entries
                if name_lower.startswith("@system32") or "\\drivers\\" in name_lower:
                    continue

                devices.append((idx, name))
        except Exception:
            pass
        return devices

    def set_device_index(self, device_index: int | None) -> None:
        """Update the input device index. Takes effect on next recording start."""
        with self._lock:
            self.device_index = device_index
            # If currently recording, restart stream with new device
            if self._recording and self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    device=self.device_index,
                    blocksize=512,
                    callback=self._audio_callback,
                )
                self._stream.start()

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Run install_windows.bat first.")
        with self._lock:
            if self._recording:
                return
            self._chunks = []
            self._pending_chunk = []
            self._pending_samples = 0
            self._chunk_index = 0
            self._chunk_cutoff = 0
            self._bar_history = [0.05] * 16
            self._started_at = time.monotonic()
            self._recording = True
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                device=self.device_index,
                blocksize=512,
                callback=self._audio_callback,
            )
            self._stream.start()

    def _dispatch_chunk(self) -> None:
        """Hand a completed ~20s slice to the background transcriber (call under lock)."""
        if not self._pending_chunk or self.on_chunk is None:
            return
        samples = np.concatenate(self._pending_chunk, axis=0)
        index = self._chunk_index
        self._chunk_index += 1
        self._chunk_cutoff += int(samples.size)
        self._pending_chunk = []
        self._pending_samples = 0
        # The callback runs on the audio thread — never do GPU work here.
        self.on_chunk(samples, index)

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        del frames, time_info, status
        chunk = indata.copy()
        with self._lock:
            if not self._recording:
                return
            self._chunks.append(chunk)
            self._pending_chunk.append(chunk)
            self._pending_samples += int(chunk.size)
            elapsed = time.monotonic() - self._started_at
            if (
                elapsed >= CHUNK_AFTER_SECONDS
                and self._pending_samples >= int(self.sample_rate * CHUNK_SECONDS)
            ):
                self._dispatch_chunk()

        if self.on_levels is not None:
            float_samples = chunk.astype(np.float32).flatten() / 32768.0
            rms = float(np.sqrt(np.mean(float_samples * float_samples) + 1e-9))
            level = min(1.0, max(0.06, rms * 7.5))
            # Shift bar visualizer smoothly
            self._bar_history = self._bar_history[1:] + [level]
            try:
                self.on_levels(list(self._bar_history))
            except Exception:
                pass

    def stop_and_save(self, cache_dir: Path | None = None) -> RecordingResult | None:
        """Stop capturing and persist WAV to disk immediately (even on Escape cancel)."""
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            stream = self._stream
            self._stream = None
            chunks = self._chunks
            self._chunks = []
            pending = list(self._pending_chunk)
            self._pending_chunk = []
            self._pending_samples = 0
            cutoff = self._chunk_cutoff
            duration_ms = int((time.monotonic() - self._started_at) * 1000)

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        if not chunks:
            return None

        if pending and pending[0].size >= int(self.sample_rate * CHUNK_SECONDS):
            # A full slice finished right at the end — hand it off too.
            with self._lock:
                self._pending_chunk = list(pending)
                self._dispatch_chunk()
            cutoff = self._chunk_cutoff

        audio = np.concatenate(chunks, axis=0)
        if audio.size == 0:
            return None

        peak = float(np.max(np.abs(audio))) / 32768.0
        target_dir = cache_dir or get_audio_cache_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = f"rec_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
        out_path = target_dir / filename

        # 48-hour vault backup is written off the hot path; inference uses RAM.
        threading.Thread(
            target=save_pcm16_wav,
            args=(out_path, audio.copy(), self.sample_rate),
            name="CadenceVaultWriter",
            daemon=True,
        ).start()

        return RecordingResult(
            audio_path=out_path,
            duration_ms=duration_ms,
            peak_level=peak,
            samples=audio.flatten(),
            chunk_cutoff_samples=cutoff,
        )


def save_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    """Write mono int16 numpy samples to a standard 16 kHz WAV file."""
    pcm = np.asarray(samples, dtype=np.int16).flatten()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
