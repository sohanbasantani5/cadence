"""Local English ASR model registry, smart local-directory detection, and in-app downloader.

Three models ship in the registry:

  #1 parakeet_v3 — NVIDIA Parakeet TDT 0.6B v3 (INT8)   ~670 MB  Grade A  (default)
  #2 canary_180m  — NVIDIA Canary 180M Flash (INT8)      ~213 MB  Grade B+
  #3 whisper_small_en — Whisper Small English (INT8)     ~248 MB  Grade B

Downloads fetch 8 MiB blocks over ~10 parallel connections straight from Hugging Face
with atomic resume/retry and a live ``(downloaded, total, eta_seconds)`` callback — no
visible console window. See ``cadence.core.downloader``.
Before downloading we scan the local PC folders for the same files and hard-link /
copy them in place with zero re-download.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from cadence.config import get_models_dir
from cadence.core.downloader import (
    LEGACY_SUFFIX,
    META_SUFFIX,
    PART_SUFFIX,
    DownloadCancelled,
    DownloadError,
    ParallelDownloader,
    cleanup_partials,
    make_client,
)

_HF_RESOLVE = "https://huggingface.co/{repo_id}/resolve/main/{path}"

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
    # Whisper int8 graphs stored under the exact names onnx-asr globs for (``**/encoder_model.onnx``,
    # underscore). A hyphen here makes ``load_model("whisper")`` raise ModelFileNotFoundError.
    ModelFile("onnx/encoder_model_int8.onnx", "encoder_model.onnx"),
    ModelFile("onnx/decoder_model_merged_int8.onnx", "decoder_model_merged.onnx"),
)

_DEFAULT_FILES_WHISPER_TURBO = _DEFAULT_FILES_WHISPER  # same layout, larger int8 graphs

# fp16 graphs: ~10x faster than int8 on an NVIDIA GPU (0.3 s vs 3 s per 28 s window), slow on CPU.
_DEFAULT_FILES_WHISPER_TURBO_GPU = (
    ModelFile("config.json", "config.json"),
    ModelFile("vocab.json", "vocab.json"),
    ModelFile("added_tokens.json", "added_tokens.json"),
    ModelFile("onnx/encoder_model_fp16.onnx", "encoder_model.onnx"),
    ModelFile("onnx/decoder_model_merged_fp16.onnx", "decoder_model_merged.onnx"),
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

_register(
    ModelSpec(
        id="whisper_large_v3_turbo",
        name="Whisper Large V3 Turbo (INT8)",
        repo_id="onnx-community/whisper-large-v3-turbo",
        size_mb=1085,
        grade="A",
        speed_bars=4,
        description=(
            "Most accurate local option for Indian English and Hinglish, for PCs without an "
            "NVIDIA GPU (about 3-6 s per dictation on CPU). With a GPU, use the GPU version."
        ),
        asr_model_name="whisper",
        files=_DEFAULT_FILES_WHISPER_TURBO,
        quantization=None,
    )
)

_register(
    ModelSpec(
        id="whisper_large_v3_turbo_gpu",
        name="Whisper Large V3 Turbo · GPU (FP16)",
        repo_id="onnx-community/whisper-large-v3-turbo",
        size_mb=1620,
        grade="A",
        speed_bars=10,
        description=(
            "Same accuracy as Turbo, about 0.3 s per dictation on an NVIDIA GPU. "
            "Needs the GPU pack; very slow on CPU."
        ),
        asr_model_name="whisper",
        files=_DEFAULT_FILES_WHISPER_TURBO_GPU,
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


def has_partial_files(directory: Path) -> bool:
    """True when ``directory`` holds unfinished ``.part`` / ``.part.json`` / ``.tmp`` files."""
    if not directory.is_dir():
        return False
    return any(
        next(directory.glob("*" + suffix), None) is not None
        for suffix in (PART_SUFFIX, META_SUFFIX, LEGACY_SUFFIX)
    )


def _files_complete(
    directory: Path, required: tuple[str, ...], min_size: int = 64, strict: bool = True
) -> bool:
    """Every required ONNX/tokenizer file exists and is non-empty.

    ``strict`` also rejects a folder with unfinished ``.part``/``.tmp`` files beside the
    model (used for Cadence's own install folder; browser downloads in other folders are
    none of our business).
    """
    if not directory.is_dir() or (strict and has_partial_files(directory)):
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
        if _files_complete(directory, spec.required_files, strict=directory == own):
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
# Parallel Range download with live progress, ETA, resume and cancel
# ----------------------------------------------------------------------

def _file_url(spec: ModelSpec, mf: ModelFile) -> str:
    return _HF_RESOLVE.format(repo_id=spec.repo_id, path=mf.remote)


def _cleanup_partials(target: Path) -> None:
    """Remove unfinished temp files left by a cancelled/failed download."""
    cleanup_partials(target)


def download_model(
    spec: ModelSpec,
    progress: Callable[[int, int, float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    dest_dir: Path | None = None,
    *,
    force: bool = False,
    client=None,
) -> tuple[bool, str]:
    """Download every file of ``spec`` into its install directory.

    Files download concurrently and each file is fetched in parallel Range blocks.
    Returns ``(ok, message)``. ``progress`` receives ``(bytes_downloaded, total_bytes,
    eta_seconds)`` aggregated across all files. ``force`` re-downloads files that already
    exist (the old copy stays in place until the new one is complete).
    """
    target = dest_dir or spec.model_dir()
    target.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    client = client or make_client()
    downloader = ParallelDownloader(client, progress=progress, cancel=cancel, force=force)
    try:
        downloader.run([(_file_url(spec, mf), target / mf.local) for mf in spec.files])
    except DownloadCancelled:
        _cleanup_partials(target)
        return False, "Download cancelled."
    except DownloadError as exc:
        return False, f"Download failed: {exc}. Progress is kept - press Download to resume."
    except Exception as exc:  # pragma: no cover - unexpected edge cases
        return False, f"Download failed: {exc}"
    finally:
        if own_client:
            client.close()

    # Final sanity check: all required files present and complete
    if not _files_complete(target, spec.required_files):
        return False, "Download finished but files are missing - please try again."
    return True, "Model downloaded and verified."


# ----------------------------------------------------------------------
# High-level entry point used by the UI: local scan first, then download
# ----------------------------------------------------------------------

def download_model_with_progress(
    spec: ModelSpec,
    progress: Callable[[int, int, float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    local_dirs: list[Path] | None = None,
    force: bool = False,
) -> tuple[bool, str]:
    """Fetch a model, preferring a zero-download local match (unless ``force``).

    1. Scans local PC folders for the model's required files.
    2. If found, links/copies them into the install dir instantly.
    3. Otherwise downloads in parallel Range blocks with resume, progress, and ETA.
    """
    cancel_fn = cancel or (lambda: False)
    dirs = list(local_dirs or local_search_dirs())

    if progress:
        progress(0, 0, 0.0)

    found, source = (False, None) if force else find_local_model(spec, dirs)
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

    ok, msg = download_model(spec, progress_adapter, cancel_fn, force=force)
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
    # The provider choice (auto / local-only) is the user's; a model download never overrides it.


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


def cleanup_incomplete_models(models_dir: Path | None = None) -> list[Path]:
    """Remove unfinished downloads under the models folder; return what was removed.

    * Registry model folders that are not complete (partial or corrupt files) are deleted.
    * Leftover ``.part`` / ``.part.json`` / ``.tmp`` files in any other folder are deleted.

    Complete models and every non-model file are left untouched.
    """
    root = models_dir or get_models_dir()
    removed: list[Path] = []
    if not root.is_dir():
        return removed
    registry = {spec.slug: spec for spec in MODEL_REGISTRY.values()}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        spec = registry.get(folder.name)
        if spec is not None and not _files_complete(folder, spec.required_files):
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder)
        elif has_partial_files(folder):
            cleanup_partials(folder)
            removed.append(folder)
    return removed

