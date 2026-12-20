"""Local meeting recorder: mic (+ system loopback when available), 5-minute WAV chunks.

Audio streams to ``<app-data>/meetings/<meeting_id>/chunk_NNN.wav`` as it is captured,
so multi-hour meetings stay light on RAM and nothing is lost if the app closes mid-meeting.
Falls back to mic-only with a status note when system-audio loopback is unavailable.
"""

from __future__ import annotations

import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from cadence.config import get_meetings_dir
from cadence.core.dsp import TARGET_RATE, StreamResampler

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None

CHUNK_SECONDS = 300  # 5-minute rolling chunks


@dataclass
class MeetingChunk:
    index: int
    path: Path
    start_sec: float
    duration_sec: float


class MeetingRecorder:
    """Records mic (+ system loopback mix when available) into rolling 16 kHz WAV chunks."""

    def __init__(
        self,
        meeting_id: int,
        *,
        meetings_root: Path | None = None,
        chunk_seconds: float = CHUNK_SECONDS,
        on_chunk: Callable[[MeetingChunk], None] | None = None,
        device_index: int | None = None,
        device_name: str = "",
        include_system_audio: bool = True,
    ) -> None:
        self.meeting_id = int(meeting_id)
        self.root = Path(meetings_root) if meetings_root else get_meetings_dir()
        self.folder = self.root / str(self.meeting_id)
        self.chunk_seconds = float(chunk_seconds)
        self.on_chunk = on_chunk
        self.device_index = device_index
        self.device_name = device_name or ""
        self.include_system_audio = bool(include_system_audio)

        self._lock = threading.Lock()
        self._buffer: list[np.ndarray] = []
        self._buffer_samples = 0
        self._chunk_index = 0
        self._chunks: list[MeetingChunk] = []
        self._state = "idle"  # idle | recording | paused | stopped
        self._started_mono: float | None = None
        self._accumulated = 0.0  # elapsed seconds excluding paused spans
        self._streams: list = []
        self._resampler: StreamResampler | None = None
        self.loopback_active = False
        self.status_note = ""

    # ---- state ------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_recording(self) -> bool:
        return self._state == "recording"

    @property
    def chunks(self) -> list[MeetingChunk]:
        return list(self._chunks)

    @property
    def folder_path(self) -> Path:
        return self.folder

    def elapsed_seconds(self) -> float:
        with self._lock:
            if self._state == "recording" and self._started_mono is not None:
                return self._accumulated + (time.monotonic() - self._started_mono)
            return self._accumulated

    def elapsed_text(self) -> str:
        total = int(self.elapsed_seconds())
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    # ---- device discovery ---------------------------------------------------

    def detect_loopback(self) -> int | None:
        """Index of a system-audio loopback/monitor input device, if one exists.

        Windows: WASAPI loopback devices.
        Linux: PipeWire/PulseAudio monitor sources (name contains 'monitor').
        """
        if sd is None:
            return None
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
        except Exception:  # noqa: BLE001
            return None
        for idx, dev in enumerate(devices):
            name = str(dev.get("name", ""))
            name_lower = name.lower()
            try:
                host = str(hostapis[int(dev.get("hostapi", -1))].get("name", ""))
            except Exception:  # noqa: BLE001
                host = ""
            host_lower = host.lower()
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            if sys.platform == "win32":
                if "loopback" in name_lower and "wasapi" in host_lower:
                    return idx
            else:
                # PipeWire/PulseAudio expose monitor sources (e.g. "*.monitor").
                if "monitor" in name_lower and ("pulse" in host_lower or "pipewire" in host_lower or "alsa" in host_lower or host_lower == ""):
                    return idx
                if "loopback" in name_lower:
                    return idx
        return None

    def _open_stream(self, device: int | None, *, loopback: bool):
        if sd is None:
            raise RuntimeError("sounddevice is not installed")
        rate = TARGET_RATE
        try:
            info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
            rate = int(float(info.get("default_samplerate") or TARGET_RATE))
        except Exception:  # noqa: BLE001
            rate = TARGET_RATE
        stream = sd.InputStream(
            samplerate=rate, channels=1, dtype="int16", device=device,
            blocksize=max(160, int(rate * 0.02)), latency="low",
            callback=self._audio_callback,
        )
        stream.start()
        self._streams.append(stream)
        if self._resampler is None:
            self._resampler = StreamResampler(rate, TARGET_RATE)
        return stream

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        del frames, time_info, status
        if self._state != "recording":
            return
        block = np.asarray(indata[:, 0], dtype=np.int16)
        if self._resampler is not None:
            block = self._resampler.process(block)
        if block.size:
            self.feed_pcm(block)

    # ---- transport ------------------------------------------------------------

    def start(self) -> None:
        if self._state == "recording":
            return
        with self._lock:
            resuming = self._state == "paused"
            self.folder.mkdir(parents=True, exist_ok=True)
            self._state = "recording"
            self._started_mono = time.monotonic()
        if resuming:
            self._open_streams()
            return
        self._open_streams()

    def _open_streams(self) -> None:
        self.loopback_active = False
        self.status_note = ""
        if sd is None:
            self.status_note = "sounddevice unavailable — recording via feed only"
            return
        try:
            self._open_stream(self.device_index, loopback=False)
        except Exception as exc:  # noqa: BLE001
            self.status_note = f"Microphone unavailable ({exc}); system audio only"
        if self.include_system_audio:
            loopback_idx = self.detect_loopback()
            if loopback_idx is not None:
                try:
                    self._open_stream(loopback_idx, loopback=True)
                    self.loopback_active = True
                except Exception:  # noqa: BLE001 - graceful mic-only fallback
                    self.loopback_active = False
            if not self.loopback_active:
                self.status_note = (
                    "System audio loopback unavailable on this device — recording microphone only."
                )

    def pause(self) -> None:
        with self._lock:
            if self._state != "recording":
                return
            self._accumulated += time.monotonic() - (self._started_mono or time.monotonic())
            self._started_mono = None
            self._state = "paused"
        self._close_streams()
        self._flush_chunk()

    def stop(self) -> list[MeetingChunk]:
        with self._lock:
            if self._state == "recording" and self._started_mono is not None:
                self._accumulated += time.monotonic() - self._started_mono
            self._started_mono = None
            self._state = "stopped"
        self._close_streams()
        self._flush_chunk()
        return list(self._chunks)

    def _close_streams(self) -> None:
        for stream in self._streams:
            try:
                stream.stop(); stream.close()
            except Exception:  # noqa: BLE001
                pass
        self._streams = []

    # ---- chunking ------------------------------------------------------------

    def feed_pcm(self, samples16k: np.ndarray) -> None:
        """Append 16 kHz mono PCM; flushes a chunk each time the window fills."""
        samples = np.asarray(samples16k, dtype=np.int16).ravel()
        if samples.size == 0:
            return
        with self._lock:
            self._buffer.append(samples.copy())
            self._buffer_samples += int(samples.size)
        limit = int(self.chunk_seconds * TARGET_RATE)
        while self._buffer_samples >= limit:
            self._flush_chunk(limit_samples=limit)

    def _flush_chunk(self, limit_samples: int | None = None) -> MeetingChunk | None:
        with self._lock:
            if not self._buffer or self._buffer_samples <= 0:
                return None
            take = self._buffer_samples if limit_samples is None else min(limit_samples, self._buffer_samples)
            parts: list[np.ndarray] = []
            remaining = take
            while remaining > 0 and self._buffer:
                first = self._buffer[0]
                if first.size <= remaining:
                    parts.append(first); remaining -= first.size; self._buffer.pop(0)
                else:
                    parts.append(first[:remaining]); self._buffer[0] = first[remaining:]; remaining = 0
            self._buffer_samples -= take
            index = self._chunk_index
            self._chunk_index += 1
            start_sec = index * self.chunk_seconds
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        self.folder.mkdir(parents=True, exist_ok=True)
        out = self.folder / f"chunk_{index:03d}.wav"
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(TARGET_RATE)
            wf.writeframes(audio.tobytes())
        chunk = MeetingChunk(index=index, path=out, start_sec=start_sec,
                             duration_sec=audio.size / TARGET_RATE)
        with self._lock:
            self._chunks.append(chunk)
        if self.on_chunk is not None:
            try:
                self.on_chunk(chunk)
            except Exception:  # noqa: BLE001 - a callback must never break recording
                pass
        return chunk

    def chunk_paths(self) -> list[Path]:
        if self.folder.is_dir():
            return sorted(self.folder.glob("chunk_*.wav"))
        return [c.path for c in self._chunks]
