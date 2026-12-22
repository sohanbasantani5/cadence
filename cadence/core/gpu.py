"""Optional NVIDIA GPU pack: onnxruntime-gpu + CUDA 13 + cuDNN 9, downloaded on demand.

The installer stays CPU-only. The pack unpacks into %APPDATA%\\Cadence\\gpu. On the next launch
``enable()`` makes ``import onnxruntime`` load the GPU build from there, and ``providers()``
puts CUDA first for local models. Any failure leaves the CPU build in charge.
"""

from __future__ import annotations

import importlib.machinery
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Callable

from cadence.config import get_app_data_dir, get_cadence_logger
from cadence.core.downloader import (
    DownloadCancelled,
    DownloadError,
    ParallelDownloader,
    cleanup_partials,
    make_client,
)

_LOG = get_cadence_logger(__name__)

_PYPI = "https://files.pythonhosted.org/packages/"
# Pinned set. onnxruntime-gpu 1.32.0 (CPython 3.12, same version as the bundled CPU build) is
# built for CUDA 13 (NVIDIA driver 580+). On Windows it needs cuBLAS, cudart, cuFFT (+nvJitLink)
# and cuDNN 9; nvrtc and cuRAND are Linux-only for it, so they are skipped.
WHEELS = (
    _PYPI + "ee/3b/6ce3c2548db5f8f3e639373640fa7f7fcdbcbce7b754971c0b293ab105b5/onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl",
    _PYPI + "37/8c/a1a67a5279c74ee8c81645b7525f20fe9a7470015d5af6c6a0146a9b6977/nvidia_cuda_runtime-13.5.76-py3-none-win_amd64.whl",
    _PYPI + "a9/c8/1cffcc871945b15f841dc38b0667cc9c47581e355765f6a334e5718bdf5f/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl",
    _PYPI + "72/1f/be49a32a69014d8fb1d11542928deb9bb23c187c8164a3b4d091d33986a4/nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl",
    _PYPI + "29/cc/bcf51cdb1086e551c63af58ec0cd2d2bdf97c1e7319f7f751ef7cd028375/nvidia_cufft-12.5.0.65-py3-none-win_amd64.whl",
    _PYPI + "8c/e0/386cbba6ed9cf24475c44c4e85275c5e3c07fdc7a398c5dc6468cacadb39/nvidia_nvjitlink-13.5.79-py3-none-win_amd64.whl",
)
DOWNLOAD_MB = 1160
PACK_NAME = "onnxruntime-gpu 1.32.0 + CUDA 13 + cuDNN 9"
_READY = "ready.txt"

# True once enable() routed onnxruntime to the GPU build in this process.
ACTIVE = False
_preloaded = False
_capi_dir: Path | None = None


def gpu_dir() -> Path:
    return get_app_data_dir() / "gpu"


def _capi(root: Path) -> Path:
    return root / "onnxruntime" / "capi"


def is_installed(root: Path | None = None) -> bool:
    return ((root or gpu_dir()) / _READY).is_file()


def has_nvidia_gpu() -> bool:
    """The NVIDIA driver installs nvcuda.dll; without it CUDA can never load."""
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return os.name == "nt" and (system / "nvcuda.dll").is_file()


def download_gpu_pack(
    progress: Callable[[int, int, float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    root: Path | None = None,
    client=None,
) -> tuple[bool, str]:
    """Download the pinned wheels in parallel Range blocks (resumable), then unpack them."""
    if not has_nvidia_gpu():
        return False, "No NVIDIA GPU driver found on this PC (nvcuda.dll is missing)."
    root = root or gpu_dir()
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    jobs = [(url, downloads / url.rsplit("/", 1)[1]) for url in WHEELS]
    own_client = client is None
    client = client or make_client()
    try:
        ParallelDownloader(client, progress=progress, cancel=cancel).run(jobs)
    except DownloadCancelled:
        cleanup_partials(downloads)
        return False, "Download cancelled."
    except DownloadError as exc:
        return False, f"Download failed: {exc}. Progress is kept - press Download to resume."
    finally:
        if own_client:
            client.close()
    try:
        _unpack(root, [path for _, path in jobs])
    except (OSError, zipfile.BadZipFile) as exc:
        return False, f"Could not unpack the GPU pack: {exc}"
    shutil.rmtree(downloads, ignore_errors=True)
    (root / _READY).write_text(PACK_NAME + "\n", encoding="utf-8")
    return True, "GPU pack installed. Restart Cadence to run local models on your NVIDIA GPU."


def _unpack(root: Path, wheels: list[Path]) -> None:
    """onnxruntime/ from the onnxruntime-gpu wheel; every NVIDIA DLL flat into onnxruntime/capi."""
    for stale in root.glob("onnxruntime*"):
        shutil.rmtree(stale, ignore_errors=True)
    capi = _capi(root)
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as zf:
            for info in zf.infolist():
                name = info.filename
                if name.startswith("onnxruntime"):  # package + its dist-info
                    zf.extract(info, root)
                elif name.lower().endswith(".dll") and not info.is_dir():
                    capi.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, open(capi / Path(name).name, "wb") as dst:
                        shutil.copyfileobj(src, dst)


class _GpuOrtFinder:
    """Resolves the top-level ``onnxruntime`` package from the GPU pack, ahead of the bundle."""

    def __init__(self, root: Path) -> None:
        self._path = [str(root)]

    def find_spec(self, name, path=None, target=None):
        if name == "onnxruntime":
            return importlib.machinery.PathFinder.find_spec(name, self._path)
        if name.startswith("onnxruntime."):  # submodules live under the GPU package's __path__
            return importlib.machinery.PathFinder.find_spec(name, path)
        return None


def enable(root: Path | None = None) -> bool:
    """Route ``import onnxruntime`` to the GPU pack. Call before anything imports onnxruntime."""
    global ACTIVE
    root = (root or gpu_dir()).resolve()  # add_dll_directory needs an absolute path
    if ACTIVE or not is_installed(root) or not has_nvidia_gpu() or "onnxruntime" in sys.modules:
        return ACTIVE
    capi = _capi(root)
    # cuDNN loads its own sub-libraries by name, so the folder must be on PATH too.
    os.environ["PATH"] = str(capi) + os.pathsep + os.environ.get("PATH", "")
    os.add_dll_directory(str(capi))
    sys.meta_path.insert(0, _GpuOrtFinder(root))
    global _capi_dir
    _capi_dir = capi
    ACTIVE = True
    _LOG.info("GPU pack enabled from %s", root)
    return True


def providers() -> list[str]:
    """Execution providers for local models: CUDA first when the GPU pack is active."""
    global _preloaded
    if not ACTIVE:
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return ["CPUExecutionProvider"]
        if not _preloaded:
            ort.preload_dlls(directory=str(_capi_dir))
            _preloaded = True
    except Exception as exc:  # broken pack -> CPU, never a crash
        _LOG.warning("GPU pack unusable, staying on CPU: %s", exc)
        return ["CPUExecutionProvider"]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]
