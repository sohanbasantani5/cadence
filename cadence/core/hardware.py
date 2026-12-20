"""Dynamic hardware / execution-provider detection for Cadence.

No GPU model is ever hardcoded: the UI reflects the *actual* ONNX Runtime
provider in use, and gracefully reports CPU on machines without an NVIDIA GPU.
"""

from __future__ import annotations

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

    Only a loaded model's recorded providers count. Importing ``onnxruntime`` just to ask
    cost ~0.6 s on the UI thread at startup, and the slim CPU build never has CUDA.
    """
    return cuda_is_active()


def readiness_label() -> str:
    """Short suffix used by the sidebar pill and Engine Status card."""
    return "GPU Ready" if gpu_ready() else "CPU Ready"
