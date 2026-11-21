"""Pluggable ASR transcriber defaulting to local NVIDIA Parakeet TDT 0.6B v3."""

from __future__ import annotations

import threading
import logging
import os
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from cadence.config import get_cadence_logger
from cadence.core.hardware import record_execution_providers

_LOG = get_cadence_logger(__name__)


def _prepare_cuda_dlls() -> None:
    site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    directories = list(site.glob("*/bin")) if site.is_dir() else []
    # Frozen build: --collect-binaries nvidia lands under _MEIPASS\nvidia\*\bin
    frozen_root = Path(getattr(sys, "_MEIPASS", "") or "") / "nvidia"
    if frozen_root.is_dir():
        directories.extend(frozen_root.glob("*/bin"))
    # msvc-runtime ships its redistributable DLLs beside the Python packages.
    directories.append(site.parent)
    for directory in directories:
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(directory))
            except OSError:
                pass


class TranscriberError(RuntimeError):
    """Raised when transcription fails (audio remains saved locally for Retry)."""


class Transcriber:
    """Supports local Parakeet v3 (onnx-asr), local Parakeet HTTP server, or cloud OpenAI-compatible ASR."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._onnx_model: Any = None
        self._loaded_model_key: tuple[str, str, str | None] | None = None
        self._warmup_done = False

    def warmup(self, settings: dict[str, str]) -> None:
        """Pre-load Parakeet v3 INT8 ONNX model and run a dummy inference to compile CUDA kernels in VRAM."""
        if self._warmup_done:
            return
        provider = settings.get("asr_provider", "parakeet_onnx").strip().lower()
        if provider != "parakeet_onnx":
            return
        model_dir = settings.get("parakeet_model_dir", "").strip()
        if not model_dir or not Path(model_dir).is_dir():
            return
        model_name = settings.get("parakeet_model_name", "nemo-parakeet-tdt-0.6b-v3").strip()
        quantization = "int8" if (Path(model_dir) / "encoder-model.int8.onnx").is_file() else None
        key = (model_name, model_dir, quantization)

        with self._lock:
            try:
                _prepare_cuda_dlls()
                import onnxruntime
                preload = getattr(onnxruntime, "preload_dlls", None)
                if callable(preload):
                    preload()
                import onnx_asr

                kwargs = {"path": model_dir}
                kwargs["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if quantization:
                    kwargs["quantization"] = quantization
                self._onnx_model = onnx_asr.load_model(model_name, **kwargs)
                self._loaded_model_key = key
                asr = getattr(self._onnx_model, "asr", None)
                sessions = [getattr(asr, name, None) for name in ("_encoder", "_decoder_joint")] if asr else []
                loaded = [session.get_providers() for session in sessions if session is not None and hasattr(session, "get_providers")]
                _LOG.info("Parakeet ONNX execution providers (warmup): %s", loaded or "unknown")
                if loaded:
                    record_execution_providers(loaded)

                # Run a dummy 0.5s silent inference to compile CUDA kernels
                rate = 16000
                dummy_samples = np.zeros(int(rate * 0.5), dtype=np.int16)
                import tempfile as _tempfile
                fd, name = _tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                dummy_path = Path(name)
                try:
                    import wave as _wave
                    with _wave.open(str(dummy_path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(rate)
                        wf.writeframes(dummy_samples.tobytes())
                    _ = self._onnx_model.recognize(str(dummy_path))
                finally:
                    dummy_path.unlink(missing_ok=True)

                self._warmup_done = True
                _LOG.info("Parakeet v3 warmup complete")
            except Exception as exc:
                _LOG.warning("Parakeet v3 warmup failed (will lazy-load on first use): %s", exc)
                # Reset so first real request tries again
                self._onnx_model = None
                self._loaded_model_key = None

    def reset(self) -> None:
        """Drop the cached model so a newly downloaded/activated model is used."""
        with self._lock:
            self._onnx_model = None
            self._loaded_model_key = None
            self._warmup_done = False

    def _ensure_model(self, settings: dict[str, str]):
        """Return the loaded onnx-asr model, loading it once under the lock."""
        model_name = settings.get("parakeet_model_name", "nemo-parakeet-tdt-0.6b-v3").strip()
        model_dir = settings.get("parakeet_model_dir", "").strip()
        if not model_dir:
            raise TranscriberError(
                "Local speech model folder is not configured. Download a model in Models."
            )
        if not Path(model_dir).is_dir():
            raise TranscriberError("Local speech model folder not found.")
        quantization = "int8" if (Path(model_dir) / "encoder-model.int8.onnx").is_file() else None
        key = (model_name, model_dir, quantization)

        with self._lock:
            if self._onnx_model is not None and self._loaded_model_key == key:
                return self._onnx_model
            try:
                _prepare_cuda_dlls()
                import onnxruntime

                preload = getattr(onnxruntime, "preload_dlls", None)
                if callable(preload):
                    preload()
                import onnx_asr
            except ImportError as exc:
                raise TranscriberError(
                    "onnx-asr is not installed. Run install_windows.bat first."
                ) from exc

            try:
                kwargs: dict[str, object] = {"path": model_dir}
                kwargs["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if quantization:
                    kwargs["quantization"] = quantization
                self._onnx_model = onnx_asr.load_model(model_name, **kwargs)
                self._loaded_model_key = key
                asr = getattr(self._onnx_model, "asr", None)
                sessions = [
                    getattr(asr, name, None) for name in ("_encoder", "_decoder_joint")
                ] if asr else []
                loaded = [
                    session.get_providers()
                    for session in sessions
                    if session is not None and hasattr(session, "get_providers")
                ]
                _LOG.info("Parakeet ONNX execution providers: %s", loaded or "unknown")
                if loaded:
                    record_execution_providers(loaded)
            except Exception as exc:
                raise TranscriberError(f"Failed to load local speech model: {exc}") from exc
            return self._onnx_model

    def transcribe_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        settings: dict[str, str],
    ) -> str:
        """Recognize a float32 numpy waveform directly from RAM — no WAV roundtrip."""
        provider = settings.get("asr_provider", "parakeet_onnx").strip().lower()
        waveform = np.asarray(samples, dtype=np.float32).flatten()
        if waveform.size == 0:
            return ""
        if provider != "parakeet_onnx":
            # HTTP providers still need a file; write one in a temp location.
            fd, name = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            path = Path(name)
            try:
                from cadence.core.audio import save_pcm16_wav

                save_pcm16_wav(path, waveform, sample_rate)
                return self.transcribe(path, settings)
            finally:
                path.unlink(missing_ok=True)

        model = self._ensure_model(settings)
        normalized = normalize_waveform(waveform)
        try:
            try:
                result = model.recognize(normalized, sample_rate=sample_rate)
            except TypeError:
                # Older onnx-asr builds expect a positional sample_rate.
                result = model.recognize(normalized, sample_rate)
        except Exception as exc:
            raise TranscriberError(f"Parakeet v3 inference failed: {exc}") from exc
        return _flatten_result(result)

    def transcribe(self, audio_path: Path, settings: dict[str, str]) -> str:
        if not audio_path.exists():
            raise TranscriberError(f"Audio file not found: {audio_path}")

        provider = settings.get("asr_provider", "parakeet_onnx").strip().lower()
        if provider == "parakeet_onnx":
            return self._transcribe_parakeet_onnx(audio_path, settings)
        if provider == "parakeet_http":
            return self._transcribe_http(
                audio_path,
                url=settings.get("parakeet_http_url", "http://127.0.0.1:8000/v1/audio/transcriptions"),
                model=settings.get("parakeet_model_name", "nvidia/parakeet-tdt-0.6b-v3"),
                api_key="",
            )
        if provider == "cloud_openai":
            api_key = settings.get("asr_cloud_api_key", "").strip()
            if not api_key:
                raise TranscriberError("Cloud ASR API key is missing in Engine settings.")
            return self._transcribe_http(
                audio_path,
                url=settings.get("asr_cloud_url", "https://api.groq.com/openai/v1/audio/transcriptions"),
                model=settings.get("asr_cloud_model", "whisper-large-v3-turbo"),
                api_key=api_key,
            )
        raise TranscriberError(f"Unknown ASR provider: {provider}")

    def _transcribe_parakeet_onnx(self, audio_path: Path, settings: dict[str, str]) -> str:
        model_name = settings.get("parakeet_model_name", "nemo-parakeet-tdt-0.6b-v3").strip()
        model_dir = settings.get("parakeet_model_dir", "").strip()
        if not model_dir:
            raise TranscriberError(
                "Local Parakeet model folder is not configured. Cadence will not download model weights automatically."
            )
        if not Path(model_dir).is_dir():
            raise TranscriberError(f"Local Parakeet model folder not found: {model_dir}")
        model_path = Path(model_dir)
        quantization = "int8" if (model_path / "encoder-model.int8.onnx").is_file() else None
        key = (model_name, model_dir, quantization)

        with self._lock:
            if self._onnx_model is None or self._loaded_model_key != key:
                try:
                    _prepare_cuda_dlls()
                    import onnxruntime
                    preload = getattr(onnxruntime, "preload_dlls", None)
                    if callable(preload):
                        preload()
                    import onnx_asr
                except ImportError as exc:
                    raise TranscriberError(
                        "onnx-asr is not installed. Install with: pip install onnx-asr[gpu,hub] "
                        "or switch ASR Provider to 'parakeet_http' / 'cloud_openai'."
                    ) from exc

                try:
                    kwargs = {"path": model_dir}
                    kwargs["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if quantization:
                        kwargs["quantization"] = quantization
                    self._onnx_model = onnx_asr.load_model(model_name, **kwargs)
                    self._loaded_model_key = key
                    asr = getattr(self._onnx_model, "asr", None)
                    sessions = [getattr(asr, name, None) for name in ("_encoder", "_decoder_joint")] if asr else []
                    loaded = [session.get_providers() for session in sessions if session is not None and hasattr(session, "get_providers")]
                    _LOG.info("Parakeet ONNX execution providers: %s", loaded or "unknown")
                    if loaded:
                        record_execution_providers(loaded)
                except Exception as exc:
                    raise TranscriberError(f"Failed to load local Parakeet v3 model: {exc}") from exc

            model = self._onnx_model

        # Normalize gain for soft-voice sensitivity, then trim silence with 150ms padding
        normalized_path = _normalize_and_trim(audio_path)
        try:
            result = model.recognize(str(normalized_path))
            if isinstance(result, list):
                return " ".join(str(x).strip() for x in result if str(x).strip()).strip()
            return str(result).strip()
        except Exception as exc:
            raise TranscriberError(f"Parakeet v3 inference failed: {exc}") from exc
        finally:
            if normalized_path != audio_path:
                normalized_path.unlink(missing_ok=True)

    @staticmethod
    def _transcribe_http(audio_path: Path, *, url: str, model: str, api_key: str) -> str:
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            with audio_path.open("rb") as fh:
                files = {"file": (audio_path.name, fh, "audio/wav")}
                data = {"model": model, "response_format": "json"}
                resp = httpx.post(url, headers=headers, files=files, data=data, timeout=45.0)
            resp.raise_for_status()
            payload = resp.json()
            return str(payload.get("text", "")).strip()
        except httpx.HTTPError as exc:
            raise TranscriberError(f"ASR network error: {exc}") from exc
        except Exception as exc:
            raise TranscriberError(f"ASR response parse error: {exc}") from exc


def normalize_waveform(waveform: np.ndarray, target_peak: float = 0.75, max_gain: float = 6.0) -> np.ndarray:
    """Peak-normalize a float32 waveform in RAM for soft-voice sensitivity."""
    array = np.asarray(waveform, dtype=np.float32).flatten()
    if array.size == 0:
        return array
    peak = float(np.max(np.abs(array)))
    if peak <= 1e-6:
        return array
    gain = min(target_peak / peak, max_gain)
    return np.clip(array * gain, -1.0, 1.0).astype(np.float32)


def _flatten_result(result: object) -> str:
    """Normalize onnx-asr string/list results to a single transcript string."""
    if isinstance(result, (list, tuple)):
        return " ".join(str(x).strip() for x in result if str(x).strip()).strip()
    return str(result).strip()


def _trim_silence(audio_path: Path, padding_ms: int = 150) -> Path:
    """Trim leading/trailing silence while preserving at least `padding_ms` around speech."""
    try:
        import numpy as np
        with wave.open(str(audio_path), "rb") as src:
            frames, rate, channels = src.readframes(src.getnframes()), src.getframerate(), src.getnchannels()
            samples = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            active = np.flatnonzero(np.abs(samples) > 500)
            if not len(active):
                return audio_path
            pad = int(rate * padding_ms / 1000)
            start = max(0, active[0] - pad)
            end = min(len(samples), active[-1] + pad)
            if start == 0 and end == len(samples):
                return audio_path
            fd, name = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            out_path = Path(name)
            with wave.open(str(out_path), "wb") as out:
                out.setnchannels(channels)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(frames[start * channels * 2:end * channels * 2])
            return out_path
    except Exception:
        return audio_path


def _normalize_and_trim(audio_path: Path) -> Path:
    """Apply gentle gain normalization then trim silence with 150ms padding."""
    try:
        import numpy as np
        import wave
        from cadence.core.audio import normalize_gain

        with wave.open(str(audio_path), "rb") as src:
            frames, rate, channels = src.readframes(src.getnframes()), src.getframerate(), src.getnchannels()
            samples = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)

        # Normalize gain for soft-voice sensitivity
        normalized = normalize_gain(samples, target_peak=0.75, max_gain=6.0)

        # Convert back to int16
        pcm = np.clip(normalized * 32767.0, -32768, 32767).astype(np.int16)

        # Write normalized audio to temp file, then trim silence
        fd, name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        norm_path = Path(name)
        with wave.open(str(norm_path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(pcm.tobytes())

        # Trim with 150ms padding
        trimmed = _trim_silence(norm_path, padding_ms=150)

        # Clean up normalized file if different from trimmed
        if norm_path != trimmed:
            norm_path.unlink(missing_ok=True)

        return trimmed
    except Exception:
        # Fallback to original trimming if normalization fails
        return _trim_silence(audio_path, padding_ms=150)
