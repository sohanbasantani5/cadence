"""Core engine subpackage for Cadence."""

from cadence.core.models import (
    MODEL_REGISTRY,
    default_model,
    check_local_model_files,
    download_model_with_progress,
)
