"""Local English ASR model registry, smart local-directory detection, and in-app downloader.

Three models ship in the registry:

  #1 parakeet_v3 — NVIDIA Parakeet TDT 0.6B v3 (INT8)   ~670 MB  Grade A  (default)
  #2 canary_180m  — NVIDIA Canary 180M Flash (INT8)      ~213 MB  Grade B+
  #3 whisper_small_en — Whisper Small English (INT8)     ~248 MB  Grade B

Downloads stream straight from Hugging Face in Python with resume/retry and a live
``(downloaded, total, eta_seconds)`` progress callback — no visible console window.
Before downloading we scan the local PC folders for the same files and hard-link /
copy them in place with zero re-download.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from cadence.config import get_app_data_dir, get_models_dir

_HF_RESOLVE = "https://huggingface.co/{repo_id}/resolve/main/{path}"
_DOWNLOAD_TIMEOUT = 60.0
_CHUNK = 1024 * 64
_MAX_RETRIES = 3

# Project root (parent of the cadence package dir holding this file)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelFile:
    """One downloadable file: remote path on HF -> local file name in the model dir."""

    remote: str
    local: str


@dataclass(frozen=True)
class ModelSpec:
    """One entry in the 3-model English registry."""

    id: str
    name: str
    repo_id: str
    size_mb: int
    grade: str
    speed_bars: int  # 1..10 visual speed rating
    description: str
    asr_model_name: str  # onnx-asr model type name ("nemo-parakeet-tdt-0.6b-v3", ...)
    files: tuple[ModelFile, ...]
    quantization: str | None = None  # "int8" when int8 ONNX files are present
    default: bool = False

    @property
    def slug(self) -> str:
        return self.id

    @property
    def required_files(self) -> tuple[str, ...]:
        return tuple(f.local for f in self.files)

    @property
    def total_size_mb(self) -> int:
        return self.size_mb

    def model_dir(self) -> Path:
        return get_models_dir() / self.slug


# ----------------------------------------------------------------------
# 3-model English registry
# ----------------------------------------------------------------------

MODEL_REGISTRY: dict[str, ModelSpec] = {}

_DEFAULT_FILES_PARAKEET = (
    ModelFile("config.json", "config.json"),
    ModelFile("vocab.txt", "vocab.txt"),
    ModelFile("nemo128.onnx", "nemo128.onnx"),
    ModelFile("encoder-model.int8.onnx", "encoder-model.int8.onnx"),
    ModelFile("decoder_joint-model.int8.onnx", "decoder_joint-model.int8.onnx"),
)

_DEFAULT_FILES_CANARY = (
    ModelFile("config.json", "config.json"),
    ModelFile("vocab.txt", "vocab.txt"),
    ModelFile("encoder-model.int8.onnx", "encoder-model.int8.onnx"),
    ModelFile("decoder-model.int8.onnx", "decoder-model.int8.onnx"),
)

_DEFAULT_FILES_WHISPER = (
    ModelFile("config.json", "config.json"),
    ModelFile("vocab.json", "vocab.json"),
    ModelFile("added_tokens.json", "added_tokens.json"),
    # Whisper small.en int8 quantized graphs, stored under the standard onnx-asr names
    # so ``onnx_asr.load_model("whisper", path=dir)`` finds them with quantization=None.
    ModelFile("onnx/encoder_model_int8.onnx", "encoder-model.onnx"),
    ModelFile("onnx/decoder_model_merged_int8.onnx", "decoder-model-merged.onnx"),
)


def _register(spec: ModelSpec) -> None:
    MODEL_REGISTRY[spec.id] = spec


_register(
    ModelSpec(
        id="parakeet_v3",
        name="NVIDIA Parakeet TDT 0.6B v3 (INT8)",
        repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
        size_mb=670,
        grade="A",
        speed_bars=9,
        description=(
            "Fastest local English transcription on GPU or CPU. Auto-punctuation. "
            "Already on this PC at %APPDATA%\\Cadence\\models\\parakeet-v3-onnx."
        ),
        asr_model_name="nemo-parakeet-tdt-0.6b-v3",
        files=_DEFAULT_FILES_PARAKEET,
        quantization="int8",
        default=True,
    )
)

_register(
    ModelSpec(
        id="canary_180m",
        name="NVIDIA Canary 180M Flash (INT8)",
        repo_id="istupakov/canary-180m-flash-onnx",
        size_mb=213,
        grade="B+",
        speed_bars=6,
        description=(
            "Compact multilingual English model; great for smaller machines and "
            "laptops without a dedicated GPU."
        ),
        asr_model_name="nemo-conformer-aed",
        files=_DEFAULT_FILES_CANARY,
        quantization="int8",
    )
)

_register(
    ModelSpec(
        id="whisper_small_en",
        name="Whisper Small English (INT8)",
        repo_id="onnx-community/whisper-small.en",
        size_mb=248,
        grade="B",
        speed_bars=4,
        description=(
            "Compact English fallback for older laptops. Runs on CPU without a GPU."
        ),
        asr_model_name="whisper",
        files=_DEFAULT_FILES_WHISPER,
        quantization=None,
    )
)


def default_model() -> ModelSpec:
    return MODEL_REGISTRY["parakeet_v3"]


def list_models() -> list[ModelSpec]:
    """Registry order: default first, then by size ascending."""
    ordered = sorted(
        (m for m in MODEL_REGISTRY.values() if not m.default),
        key=lambda m: m.size_mb,
    )
    return [default_model(), *ordered]


# ----------------------------------------------------------------------
# Local-directory detection (zero re-download when files already exist on the PC)
# ----------------------------------------------------------------------

def local_search_dirs() -> list[Path]:
    """Folders scanned for pre-existing model files, most preferred first."""
    dirs: list[Path] = [get_models_dir()]
    if os.name == "nt":
        home = Path.home()
        dirs += [
            home / "Downloads",
            home / ".cache" / "huggingface",
            PROJECT_ROOT / "models",
        ]
    return [d for d in dict.fromkeys(dirs)]  # de-dup, keep order


def _files_complete(directory: Path, required: tuple[str, ...], min_size: int = 64) -> bool:
    if not directory.is_dir():
        return False
    for name in required:
        p = directory / name
        if not p.is_file() or p.stat().st_size < min_size:
            return False
    return True


def find_local_model(spec: ModelSpec, dirs: list[Path] | None = None) -> tuple[bool, Path | None]:
    """Return (True, dir) when every required file already exists under one of ``dirs``."""
    search = list(dirs or [])
    # The model's own install dir is the first place to look
    own = spec.model_dir()
    if own not in search:
        search.insert(0, own)
    for directory in search:
        if _files_complete(directory, spec.required_files):
            return True, directory
    return False, None


def check_local_model_files(spec: ModelSpec, dirs: list[Path]) -> tuple[bool, Path | None]:
    """Public wrapper matching the name used by the UI download worker."""
    return find_local_model(spec, dirs)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link when possible (instant, no extra disk), fall back to copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def link_local_files(spec: ModelSpec, source_dir: Path) -> list[Path]:
    """Link/copy every required file from ``source_dir`` into the model's install dir."""
    dest = spec.model_dir()
    dest.mkdir(parents=True, exist_ok=True)
    placed: list[Path] = []
    for mf in spec.files:
        src = source_dir / mf.remote
        if not src.is_file():
            src = source_dir / mf.local
        if src.is_file():
            _link_or_copy(src, dest / mf.local)
            placed.append(dest / mf.local)
    return placed


# ----------------------------------------------------------------------
# Download with live progress + ETA + resume
# ----------------------------------------------------------------------

def _file_url(spec: ModelSpec, mf: ModelFile) -> str:
    return _HF_RESOLVE.format(repo_id=spec.repo_id, path=mf.remote)


def _cleanup_partials(target: Path) -> None:
    """Remove any half-written ``.tmp`` files left by a cancelled/failed download."""
    try:
        for tmp in target.glob("*.tmp"):
            tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _download_one(
    client: httpx.Client,
    url: str,
    dest: Path,
    cancel: Callable[[], bool],
    progress: Callable[[int, int, float], None] | None,
    label: str,
) -> bool:
    """Stream one file to ``dest`` with resume support. Returns True on success."""
    part = Path(str(dest) + ".tmp")
    resume_at = 0
    if part.exists():
        resume_at = part.stat().st_size
        if resume_at > 0 and dest.exists() and dest.stat().st_size >= resume_at:
            # Already fully downloaded
            return True

    headers: dict[str, str] = {}
    if resume_at > 0:
        headers["Range"] = f"bytes={resume_at}-"

    attempt = 0
    while True:
        attempt += 1
        try:
            mode = "ab" if resume_at > 0 else "wb"
            with client.stream("GET", url, headers=headers, timeout=_DOWNLOAD_TIMEOUT) as resp:
                resp.raise_for_status()
                if resume_at > 0 and resp.status_code != 206:
                    # Server ignores ranges — start over
                    resume_at = 0
                    part.unlink(missing_ok=True)
                    headers = {}
                    mode = "wb"
                    continue

                total_hdr = resp.headers.get("content-length")
                total = int(total_hdr) + resume_at if total_hdr and resume_at else int(total_hdr or 0)
                downloaded = resume_at
                start = time.monotonic()
                opened = part.open(mode)
                try:
                    for chunk in resp.iter_bytes(chunk_size=_CHUNK):
                        if cancel():
                            return False
                        if not chunk:
                            continue
                        opened.write(chunk)
                        downloaded += len(chunk)
                        if progress and total:
                            elapsed = time.monotonic() - start
                            rate = downloaded / elapsed if elapsed > 0 else 0.0
                            eta = (total - downloaded) / rate if rate > 0 else 0.0
                            progress(downloaded, total, eta)
                finally:
                    opened.close()

            if cancel():
                part.unlink(missing_ok=True)
                return False
            part.replace(dest)
            return True
        except (httpx.HTTPError, OSError, httpx.TransportError):
            if cancel():
                return False
            if attempt >= _MAX_RETRIES:
                return False
            time.sleep(1.5 * attempt)


def download_model(
    spec: ModelSpec,
    progress: Callable[[int, int, float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    dest_dir: Path | None = None,
) -> tuple[bool, str]:
    """Download every file of ``spec`` into its install directory.

    Returns ``(ok, message)``. ``progress`` receives ``(bytes_downloaded, total_bytes,
    eta_seconds)`` aggregates across all files of this model.
    """
    target = dest_dir or spec.model_dir()
    target.mkdir(parents=True, exist_ok=True)
    cancel_fn = cancel or (lambda: False)

    total_bytes = 0
    for mf in spec.files:
        try:
            with httpx.stream("HEAD", _file_url(spec, mf), timeout=_DOWNLOAD_TIMEOUT) as resp:
                resp.raise_for_status()
                if cl := resp.headers.get("content-length"):
                    total_bytes += int(cl)
        except Exception:
            pass  # unknown size is fine — progress is still reported per-file

    aggregated = [0]  # downloaded so far (all files)
    start_time = time.monotonic()

    try:
        with httpx.Client(timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
            for index, mf in enumerate(spec.files):
                if cancel_fn():
                    _cleanup_partials(target)
                    return False, "Download cancelled."
                phase_label = f"Downloading {mf.local} ({index + 1}/{len(spec.files)})..."
                ok = _download_one(
                    client,
                    _file_url(spec, mf),
                    target / mf.local,
                    cancel_fn,
                    progress,
                    phase_label,
                )
                if not ok:
                    _cleanup_partials(target)
                    if cancel_fn():
                        return False, "Download cancelled."
                    return False, f"Failed to download {mf.local}."
                # Re-emit aggregate progress after each file completes
                aggregated[0] = sum(
                    (target / f.local).stat().st_size if (target / f.local).exists() else 0
                    for f in spec.files
                )
                if progress:
                    elapsed = time.monotonic() - start_time
                    rate = aggregated[0] / elapsed if elapsed > 0 else 0.0
                    agg_eta = (total_bytes - aggregated[0]) / rate if rate > 0 else 0.0
                    progress(aggregated[0], total_bytes, agg_eta)
    except Exception as exc:  # pragma: no cover - network edge cases
        return False, f"Download failed: {exc}"

    # Final sanity check: all required files present
    ok_files = all((target / name).is_file() for name in spec.required_files)
    if not ok_files:
        return False, "Download finished but files are missing — please try again."
    return True, "Model downloaded and verified."


# ----------------------------------------------------------------------
# High-level entry point used by the UI: local scan first, then download
# ----------------------------------------------------------------------

def download_model_with_progress(
    spec: ModelSpec,
    progress: Callable[[int, int, float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    local_dirs: list[Path] | None = None,
) -> tuple[bool, str]:
    """Fetch a model, preferring a zero-download local match.

    1. Scans local PC folders for the model's required files.
    2. If found, links/copies them into the install dir instantly.
    3. Otherwise downloads via httpx with resume, progress, and ETA.
    """
    cancel_fn = cancel or (lambda: False)
    dirs = list(local_dirs or local_search_dirs())

    if progress:
        progress(0, 0, 0.0)

    found, source = find_local_model(spec, dirs)
    if found:
        if source == spec.model_dir():
            return True, f"{spec.name} is already installed locally."
        try:
            placed = link_local_files(spec, source)
            if len(placed) != len(spec.required_files):
                return False, "Local model files were incomplete — starting download."
            return True, f"Model linked from {source} (zero re-download)."
        except OSError as exc:
            return False, f"Could not link local model files: {exc}"

    # Not on disk — download it
    def progress_adapter(downloaded: int, total: int, eta: float) -> None:
        if progress:
            progress(downloaded, total, eta)

    ok, msg = download_model(spec, progress_adapter, cancel_fn)
    if not ok:
        return False, msg

    # Final sanity check: all required files present
    ok_files = all((spec.model_dir() / name).is_file() for name in spec.required_files)
    if not ok_files:
        return False, "Download finished but files are missing — please try again."
    return True, f"{spec.name} downloaded successfully."


# ----------------------------------------------------------------------
# Load verification + activation
# ----------------------------------------------------------------------

def verify_model_loads(spec: ModelSpec, model_dir: Path | None = None) -> tuple[bool, str]:
    """Check that the model can be loaded by onnx-asr (CPU, no transcription)."""
    directory = model_dir or spec.model_dir()
    if not _files_complete(directory, spec.required_files):
        return False, "Model files are incomplete on disk."
    try:
        import onnx_asr  # noqa: PLC0415

        onnx_asr.load_model(
            spec.asr_model_name,
            path=str(directory),
            providers=["CPUExecutionProvider"],
            quantization=spec.quantization,
        )
        return True, f"{spec.name} loads cleanly."
    except Exception as exc:
        return False, f"{spec.name} failed to load: {exc}"


def activate_model(db, spec: ModelSpec) -> None:
    """Record ``spec`` as the active local ASR model in settings."""
    db.set_setting("asr_model_id", spec.id)
    db.set_setting("parakeet_model_name", spec.asr_model_name)
    db.set_setting("parakeet_model_dir", str(spec.model_dir()))
    db.set_setting("asr_provider", "parakeet_onnx")


def model_size_text(spec: ModelSpec) -> str:
    return f"~{spec.size_mb:,} MB"


# ----------------------------------------------------------------------
# Real on-disk deletion + download state
# ----------------------------------------------------------------------

def is_model_downloaded(spec: ModelSpec, dirs: list[Path] | None = None) -> bool:
    """True when every required file exists in the model's install dir."""
    found, _ = find_local_model(spec, dirs or [])
    return found and spec.model_dir().is_dir()


def downloaded_models() -> list[ModelSpec]:
    """All registry models whose files are present in their install dirs."""
    return [spec for spec in list_models() if is_model_downloaded(spec)]


def delete_model(spec: ModelSpec, model_dir: Path | None = None) -> tuple[bool, str]:
    """Physically delete a model's directory from disk.

    Returns ``(ok, message)``. Removes half-written ``.tmp`` files too, then
    the whole model folder via :func:`shutil.rmtree`.
    """
    target = model_dir or spec.model_dir()
    if not target.exists():
        return True, f"{spec.name} is already removed."
    _cleanup_partials(target)
    try:
        shutil.rmtree(target)
    except OSError as exc:
        return False, f"Could not delete {spec.name}: {exc}"
    if target.exists():
        return False, f"{spec.name} could not be fully removed."
    return True, f"{spec.name} deleted — {spec.size_mb:,} MB freed."
