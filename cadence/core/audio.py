"""Low-latency microphone capture (native rate -> 16 kHz), live meter levels, crash-safe WAV vault."""

from __future__ import annotations

import logging
import sys
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from cadence.config import get_audio_cache_dir
from cadence.core.dsp import TARGET_RATE, StreamResampler, meter_level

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


# Long dictations are transcribed in ~20s slices once past 15s, while the user is still
# speaking. A slice is cut once CHUNK_QUIET_BLOCKS consecutive 20ms blocks are silent (a real
# pause, not a micro-gap between words or a stop-consonant closure like the one inside "API" —
# one quiet block alone is common even mid-word, so a single block was never a safe signal). If
# speech runs on with no pause, it is force-cut at CHUNK_MAX_SECONDS so one run-on sentence can't
# grow forever. Only the final tail remains when they stop.
CHUNK_SECONDS = 20.0
CHUNK_AFTER_SECONDS = 15.0
CHUNK_MAX_SECONDS = 26.0
CHUNK_QUIET_BLOCKS = 11  # ~220ms: longer than a phoneme closure, shorter than a sentence pause
_QUIET_DBFS = -42.0  # matches transcriber.waveform_is_quiet's noise floor


def _block_is_quiet(block: np.ndarray) -> bool:
    """True when a short raw-audio block has no speech energy (a safe place to cut)."""
    x = block.astype(np.float32).reshape(-1) / 32768.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return 20.0 * np.log10(rms) < _QUIET_DBFS


SYSTEM_DEFAULT_MIC_LABEL = "System Default (Auto-Follow)"
_LEGACY_DEFAULT_MIC_LABELS = frozenset({"", "System default microphone", SYSTEM_DEFAULT_MIC_LABEL})


def is_auto_follow_mic(device_index: int | None, device_name: str) -> bool:
    """True when the choice means 'whatever Windows currently calls the default input'."""
    return device_index is None and (device_name or "") in _LEGACY_DEFAULT_MIC_LABELS


_LOG = logging.getLogger("cadence.audio")

# Streams currently open in this process; PortAudio must not be re-initialised while > 0.
_open_streams = 0
_open_lock = threading.Lock()
# Bumped whenever PortAudio re-scans devices: device indices cached before that are stale.
_device_epoch = 0


@dataclass
class _MicPlan:
    """A validated microphone choice, resolved ahead of time so a hotkey press opens instantly."""

    key: tuple[int | None, str]
    device: int | None  # PortAudio index, None = system default
    rate: int  # native capture rate that was validated
    name: str
    fallback: bool
    epoch: int


def _refresh_portaudio() -> bool:
    """Re-scan audio devices so hot-plugged mics appear (only when no stream is open)."""
    if sd is None:
        return False
    with _open_lock:
        if _open_streams:
            return False
        global _device_epoch
        try:
            sd._terminate()
            sd._initialize()
            _device_epoch += 1  # cached device indices are no longer valid
            return True
        except Exception:  # noqa: BLE001 - device scan is best effort
            return False


def _hostapi_name(dev: dict) -> str:
    try:
        return str(sd.query_hostapis()[int(dev.get("hostapi", -1))].get("name", ""))
    except Exception:  # noqa: BLE001
        return ""


def candidate_rates(native: float | int | None) -> list[int]:
    """Device native rate first, then 48 k, 44.1 k, 16 k (de-duplicated, order kept)."""
    rates: list[int] = []
    for rate in (native, 48000, 44100, TARGET_RATE):
        try:
            value = int(round(float(rate)))
        except (TypeError, ValueError):
            continue
        if value > 0 and value not in rates:
            rates.append(value)
    return rates


class AudioRecorder:
    """Captures mono audio at the mic's native rate, resampled live to 16 kHz for ASR.

    Opening a device at an unsupported rate can fail (e.g. WASAPI "Invalid sample rate"),
    so the stream always opens at a rate the device accepts and ``StreamResampler``
    converts each block. Everything downstream (chunks, previews, WAV vault) is 16 kHz.
    """

    def __init__(
        self,
        sample_rate: int = TARGET_RATE,
        device_index: int | None = None,
        on_levels: Callable[[list[float]], None] | None = None,
        on_chunk: Callable[[np.ndarray, int], None] | None = None,
        device_name: str = "",
    ) -> None:
        del sample_rate  # the pipeline rate is fixed at 16 kHz; capture rate is per device
        self.sample_rate = TARGET_RATE
        self.device_index = device_index
        self.device_name = "" if is_auto_follow_mic(device_index, device_name or "") else (device_name or "")
        self.on_levels = on_levels
        self.on_chunk = on_chunk
        self._lock = threading.Lock()
        self._stream_lock = threading.Lock()  # serialises open/close; never held in callbacks
        self._stream = None
        self._resampler: StreamResampler | None = None
        self._chunks: list[np.ndarray] = []
        self._recording = False
        self._started_at: float = 0.0
        self._bar_history = [0.05] * 16
        self._pending_chunk: list[np.ndarray] = []
        self._pending_samples = 0
        self._chunk_index = 0
        self._chunk_cutoff = 0
        self._consecutive_quiet = 0
        # What actually opened (shown in the UI / logs)
        self.capture_rate = 0
        self.active_device_name = ""
        self.used_fallback = False
        self._generation = 0  # bumped whenever a stream is opened or deliberately detached
        self._plan: _MicPlan | None = None
        self._plan_lock = threading.Lock()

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
    def list_input_devices(refresh: bool = False) -> list[tuple[int, str]]:
        """Return active microphone input devices, excluding virtual/mirror/loopback devices.

        On Windows this prefers WASAPI devices to avoid duplicate MME/DirectSound entries.
        On Linux/macOS it accepts PulseAudio/PipeWire/ALSA/CoreAudio inputs.
        """
        if sd is None:
            return []
        if refresh:
            _refresh_portaudio()
        devices: list[tuple[int, str]] = []
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get("max_input_channels", 0)) <= 0:
                    continue
                name = str(dev.get("name", f"Device {idx}"))
                host = _hostapi_name(dev)
                host_lower = host.lower()
                name_lower = name.lower()
                if sys.platform == "win32":
                    # Only include WASAPI devices on Windows to avoid duplicates.
                    if "wasapi" not in host_lower:
                        continue
                else:
                    # Exclude monitor/loopback sources from the mic picker; meeting capture handles those.
                    if "monitor" in name_lower or "loopback" in name_lower:
                        continue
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
                if name_lower.startswith("@system32") or "\\drivers\\" in name_lower:
                    continue
                devices.append((idx, name))
        except Exception:  # noqa: BLE001
            pass
        return devices

    # ---- device resolution + stream open -------------------------------

    def _key(self) -> tuple[int | None, str]:
        with self._lock:
            return (self.device_index, self.device_name)

    def prepare(self) -> bool:
        """Resolve and validate the chosen mic and its native rate WITHOUT opening a stream.

        Called at startup and whenever the mic changes (background thread), so pressing the
        hotkey never has to call ``sounddevice.query_devices()``.
        """
        if sd is None:
            return False
        with self._plan_lock:
            return self._build_plan() is not None

    def invalidate_plan(self) -> None:
        self._plan = None

    def _validate(self, device: int | None) -> tuple[int, str] | None:
        try:
            info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
        except Exception:  # noqa: BLE001
            return None
        name = str(info.get("name", "Default microphone"))
        for rate in candidate_rates(info.get("default_samplerate")):
            try:
                sd.check_input_settings(device=device, channels=1, dtype="int16", samplerate=rate)
                return rate, name
            except Exception:  # noqa: BLE001 - try the next rate
                continue
        return None

    def _build_plan(self) -> _MicPlan | None:
        key = self._key()
        device = self._resolve_device()
        fallback = False
        found = None if device == -1 else self._validate(device)
        if found is None and device is not None:
            fallback, device = True, None
            found = self._validate(None)
        if found is None:
            self._plan = None
            return None
        self._plan = _MicPlan(key, device, found[0], found[1], fallback, _device_epoch)
        return self._plan

    def current_default_device_name(self) -> str:
        """Name of the system's current default input device ('' if it cannot be queried)."""
        if sd is None:
            return ""
        try:
            info = sd.query_devices(kind="input")
        except Exception:  # noqa: BLE001
            return ""
        return str(info.get("name", "")) if info else ""

    def _resolve_device(self) -> int | None:
        """Current PortAudio index for the chosen mic (indices shift when devices change)."""
        if is_auto_follow_mic(self.device_index, self.device_name):
            return None  # system default: resolved by PortAudio at open time, every recording
        for attempt in range(2):
            try:
                devices = sd.query_devices()
            except Exception:  # noqa: BLE001
                devices = []
            idx = self.device_index
            if idx is not None and 0 <= idx < len(devices):
                dev = devices[idx]
                if int(dev.get("max_input_channels", 0)) > 0 and (
                    not self.device_name or str(dev.get("name", "")) == self.device_name
                ):
                    return idx
            if self.device_name:
                for i, dev in enumerate(devices):
                    host = _hostapi_name(dev).lower()
                    if (
                        str(dev.get("name", "")) == self.device_name
                        and int(dev.get("max_input_channels", 0)) > 0
                        and (sys.platform != "win32" or "wasapi" in host)
                    ):
                        return i
            if attempt == 0 and not _refresh_portaudio():
                break
        return -1  # chosen mic is gone

    def _open_at(self, device: int | None, rate: int, token: int):
        """Open one stream at a known-good (device, rate). No device queries; latency='low'."""
        try:
            stream = sd.InputStream(
                samplerate=rate,
                channels=1,
                dtype="int16",
                device=device,
                blocksize=max(160, int(rate * 0.02)),  # 20 ms blocks
                latency="low",
                callback=self._audio_callback,
                finished_callback=lambda: self._on_stream_finished(token),
            )
            stream.start()
            return stream
        except Exception as exc:  # noqa: BLE001
            _LOG.info("could not open device %s at %s Hz: %s", device, rate, exc)
            return None

    def _try_open(self, device: int | None, token: int):
        """Slow path: validate ``device`` and open at the first rate it accepts."""
        try:
            info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
        except Exception:  # noqa: BLE001
            return None
        name = str(info.get("name", "Default microphone"))
        for rate in candidate_rates(info.get("default_samplerate")):
            try:
                sd.check_input_settings(device=device, channels=1, dtype="int16", samplerate=rate)
            except Exception as exc:  # noqa: BLE001
                _LOG.info("mic %r refused %s Hz: %s", name, rate, exc)
                continue
            stream = self._open_at(device, rate, token)
            if stream is not None:
                return stream, rate, name
        return None

    def _open_stream(self) -> None:
        """Open the chosen mic. Fast path: a cached, validated plan (no device queries)."""
        global _open_streams
        with self._lock:
            token = self._generation + 1
        key = self._key()
        opened = None
        fallback = False
        plan = self._plan
        if plan is not None and is_auto_follow_mic(key[0], key[1]):
            # Auto-follow must track headphone plug/unplug: if Windows' default input
            # changed since the plan was validated, discard it and re-resolve now.
            current_default = self.current_default_device_name()
            if current_default and plan.name and current_default != plan.name:
                _LOG.info("system default mic changed %r -> %r; re-resolving", plan.name, current_default)
                plan = None
                self._plan = None
        if plan is not None and plan.key == key and plan.epoch == _device_epoch:
            stream = self._open_at(plan.device, plan.rate, token)
            if stream is not None:
                opened, fallback = (stream, plan.rate, plan.name), plan.fallback
            else:
                self._plan = None  # stale (mic unplugged / default changed): rebuild below
        if opened is None:
            device = self._resolve_device()
            opened = None if device == -1 else self._try_open(device, token)
            if opened is None and device is not None:
                fallback = True
                device = None
                opened = self._try_open(None, token)
            if opened is None:
                raise RuntimeError("No working microphone found. Check Settings -> Microphone.")
            self._plan = _MicPlan(key, device, opened[1], opened[2], fallback, _device_epoch)
        stream, rate, name = opened
        with _open_lock:
            _open_streams += 1
        with self._lock:
            self._resampler = StreamResampler(rate, TARGET_RATE)
            self._stream = stream
            self._generation = token
        self.capture_rate = rate
        self.active_device_name = name
        self.used_fallback = fallback
        _LOG.info("mic open: %r at %s Hz -> 16 kHz (fallback=%s)", name, rate, fallback)

    def _close(self, stream) -> None:
        global _open_streams
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:  # noqa: BLE001
            pass
        with _open_lock:
            _open_streams = max(0, _open_streams - 1)

    def _detach_stream(self):
        """Take the current stream out of service (call under self._lock)."""
        stream, self._stream = self._stream, None
        self._generation += 1  # its finished-callback is now stale
        return stream

    def _on_stream_finished(self, token: int) -> None:
        """PortAudio ended the stream on its own (mic unplugged) -> reopen the default mic."""
        with self._lock:
            lost = self._recording and token == self._generation
        if lost:
            threading.Thread(target=self._recover_stream, name="CadenceMicRecover", daemon=True).start()

    def _recover_stream(self) -> None:
        with self._stream_lock:
            with self._lock:
                if not self._recording:
                    return
                old = self._detach_stream()
            self._close(old)
            try:
                with self._lock:
                    wanted = (self.device_index, self.device_name)
                self.device_index, self.device_name = None, ""
                self._open_stream()
                self.used_fallback = True
                self.device_index, self.device_name = wanted  # retry the chosen mic next time
                _LOG.warning("mic was lost mid-recording; continued on %r", self.active_device_name)
            except Exception:  # noqa: BLE001
                _LOG.exception("mic lost and no fallback microphone available")

    def set_device_index(self, device_index: int | None, device_name: str | None = None) -> None:
        """Switch microphones now; an active recording continues on the new mic."""
        with self._lock:
            self.device_index = device_index
            if device_name is not None:
                self.device_name = "" if is_auto_follow_mic(device_index, device_name) else device_name
            recording = self._recording
        self._plan = None  # the old plan was for another mic
        if sd is None:
            return
        if not recording:
            # Re-validate the new mic in the background so the next hotkey press is instant.
            threading.Thread(target=self.prepare, name="CadenceMicPrepare", daemon=True).start()
            return
        with self._stream_lock:
            with self._lock:
                old = self._detach_stream()
            self._close(old)  # outside self._lock: stop() waits for the callback to exit
            self._open_stream()

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Run install_windows.bat first.")
        with self._stream_lock:
            with self._lock:
                if self._recording:
                    return
                self._chunks = []
                self._pending_chunk = []
                self._pending_samples = 0
                self._chunk_index = 0
                self._chunk_cutoff = 0
                self._consecutive_quiet = 0
                self._bar_history = [0.05] * 16
                self._started_at = time.monotonic()
                self._recording = True
            try:
                self._open_stream()
            except Exception:
                with self._lock:
                    self._recording = False
                raise

    def close(self) -> None:
        """Stop any open stream (app quit): avoids PortAudio's atexit crash."""
        with self._stream_lock:
            with self._lock:
                self._recording = False
                stream = self._detach_stream()
            self._close(stream)

    def samples_since(self, block_index: int) -> tuple[np.ndarray, int]:
        """Return int16 samples captured after `block_index` and the new block cursor."""
        with self._lock:
            blocks = self._chunks[block_index:]
            cursor = len(self._chunks)
        data = np.concatenate(blocks, axis=0).flatten() if blocks else np.zeros(0, dtype=np.int16)
        return data, cursor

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
        self._consecutive_quiet = 0
        # The callback runs on the audio thread — never do model work here.
        self.on_chunk(samples, index)

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        del frames, time_info, status
        with self._lock:
            if not self._recording or self._resampler is None:
                return
            chunk = self._resampler.process(indata[:, 0]).reshape(-1, 1)
            if chunk.size == 0:
                return
            self._chunks.append(chunk)
            self._pending_chunk.append(chunk)
            self._pending_samples += int(chunk.size)
            self._consecutive_quiet = self._consecutive_quiet + 1 if _block_is_quiet(chunk) else 0
            elapsed = time.monotonic() - self._started_at
            if (
                elapsed >= CHUNK_AFTER_SECONDS
                and self._pending_samples >= int(self.sample_rate * CHUNK_SECONDS)
                and (
                    self._consecutive_quiet >= CHUNK_QUIET_BLOCKS
                    or self._pending_samples >= int(self.sample_rate * CHUNK_MAX_SECONDS)
                )
            ):
                self._dispatch_chunk()

        if self.on_levels is not None:
            level = max(0.06, meter_level(chunk))
            self._bar_history = self._bar_history[1:] + [level]
            try:
                self.on_levels(list(self._bar_history))
            except Exception:  # noqa: BLE001
                pass

    def stop_and_save(self, cache_dir: Path | None = None) -> RecordingResult | None:
        """Stop capturing and persist WAV to disk immediately (even on Escape cancel)."""
        with self._stream_lock:
            with self._lock:
                if not self._recording:
                    return None
                self._recording = False
                stream = self._detach_stream()
                chunks = self._chunks
                self._chunks = []
                pending = list(self._pending_chunk)
                self._pending_chunk = []
                self._pending_samples = 0
                cutoff = self._chunk_cutoff
                duration_ms = int((time.monotonic() - self._started_at) * 1000)
            self._close(stream)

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
