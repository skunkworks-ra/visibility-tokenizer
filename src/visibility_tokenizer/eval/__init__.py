"""Calibration, spectrum metrics, continuum imaging, and rescued-band evaluation.

NEVER imports `viz/`, `matplotlib`, `encoder/`, or `flagger/`.
"""

from __future__ import annotations

from .calibrate import (
    calibrate_masks,
    chan_median,
    measure_bandpass_smoothness,
    run_kbg_chain,
    run_setjy,
)
from .imaging import (
    C_MPS,
    RAD_TO_ARCSEC,
    clean_tclean_products,
    derive_imaging_geometry,
    measure_image_stats,
    next_composite,
    read_casa_image,
    round_sig,
    run_tclean_image,
)
from .rescued import (
    compute_rescued_mask,
    evaluate_rescued_band,
    evaluate_rescued_pixels,
    find_rescued_channels,
)
from .spectrum import (
    bandpass_smoothness_rms,
    compute_ratio_metrics,
    edge_mask,
    spectrum_metrics,
)

__all__ = [
    "C_MPS",
    "RAD_TO_ARCSEC",
    "bandpass_smoothness_rms",
    "calibrate_masks",
    "chan_median",
    "clean_tclean_products",
    "compute_ratio_metrics",
    "compute_rescued_mask",
    "derive_imaging_geometry",
    "edge_mask",
    "evaluate_rescued_band",
    "evaluate_rescued_pixels",
    "find_rescued_channels",
    "measure_bandpass_smoothness",
    "measure_image_stats",
    "next_composite",
    "read_casa_image",
    "round_sig",
    "run_kbg_chain",
    "run_setjy",
    "run_tclean_image",
    "spectrum_metrics",
]
