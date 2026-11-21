"""Dynamic hardware / execution-provider detection for Cadence.

No GPU model is ever hardcoded: the UI reflects the *actual* ONNX Runtime
provider in use, and gracefully reports CPU on machines without an NVIDIA GPU.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Iterable, Sequence

# Populated by the transcriber once the Parakeet session reports its providers.
_recorded_providers: list[list[str]] | None = None


def record_execution_providers(loaded: Iterable[Sequence[str]] | None) -> None:
    """Record the execution providers reported by loaded ONNX sessions.

    Called from the transcriber thread; the UI reads it from the GUI thread.
    ``loaded`` looks like ``[['CUDAExecutionProvider', 'CPUExecutionProvider']]``.
    """
    global _recorded_providers
    _recorded_providers = (
        [[str(p) for p in group] for group in loaded] if loaded is not None else None
    )


def cuda_is_active() -> bool:
    """True only when a real loaded session reports the CUDA execution provider."""
    if not _recorded_providers:
        return False
    return any(
        any(str(p).lower() == "cudaexecutionprovider" for p in group)
        for group in _recorded_providers
    )


def gpu_ready() -> bool:
    """Whether the local engine can be presented as 'GPU Ready'.

    Prefers the provider actually recorded by the warmed-up model. Before
    warmup completes, falls back to ONNX Runtime's available providers and an
    ``nvidia-smi`` probe so the label is useful immediately and never stuck on
    a fake hardware name.
    """
    if _recorded_providers is not None:
        return cuda_is_active()

    try:
        import onnxruntime

        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            return True
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        try:
            probe = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                return True
        except Exception:
            pass
    return False


def readiness_label() -> str:
    """Short suffix used by the sidebar pill and Engine Status card."""
    return "GPU Ready" if gpu_ready() else "CPU Ready"
