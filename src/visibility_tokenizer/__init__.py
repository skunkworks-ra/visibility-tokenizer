"""Visibility Tokenizer v3: zero-retraining radio interferometry RFI flagger.

Importing ``visibility_tokenizer`` never imports ``casatools`` or ``aoflagger``.
"""

from __future__ import annotations

from .contracts import (
    DEFAULT_CHAN_EXTEND_FRAC,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_KNN,
    DEFAULT_PCA_DIMS,
    DEFAULT_PHASE_COS_FLOOR,
    DEFAULT_RESOLUTION,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
    CalibrationResult,
    FieldData,
    FlagAccounting,
    FlaggerConfig,
    ImageStats,
    MaskSet,
    RegimeDecision,
    RescuedReport,
)
from .workflows import (
    FieldStageDirs,
    run_benchmark_workflow,
    run_flag_workflow,
    run_rescue_image_workflow,
)

__version__ = "0.3.0"

__all__ = [
    "DEFAULT_CHAN_EXTEND_FRAC",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_KNN",
    "DEFAULT_PCA_DIMS",
    "DEFAULT_PHASE_COS_FLOOR",
    "DEFAULT_RESOLUTION",
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SEED",
    "CalibrationResult",
    "FieldData",
    "FieldStageDirs",
    "FlagAccounting",
    "FlaggerConfig",
    "ImageStats",
    "MaskSet",
    "RegimeDecision",
    "RescuedReport",
    "__version__",
    "run_benchmark_workflow",
    "run_flag_workflow",
    "run_rescue_image_workflow",
]
