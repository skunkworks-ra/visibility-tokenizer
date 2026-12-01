"""Publication & diagnostic visualization utilities for visibility-tokenizer v3.

Never imports ``casatools`` or ``aoflagger`` at import time.
"""

from .clusters import plot_cluster_diagnostics, summarize_clusters
from .images import plot_continuum_comparison, plot_rescued_band_comparison, plot_target_compare
from .spectra import (
    compute_spw_edge_mask,
    plot_calibrated_spectrum,
    plot_per_antenna_spectra,
    plot_spectrum_before_after,
)
from .style import (
    DISPLAY_NAMES,
    FALLBACK_CURVE_COLORS,
    GRID,
    INK,
    INK_2,
    METHOD_COLORS,
    SURFACE,
    WATERFALL_PALETTE,
    display_name,
    method_color,
    place_header,
    style_axis,
)
from .waterfall import plot_baseline_mask_comparison, plot_roundtrip_waterfall

__all__ = [
    "DISPLAY_NAMES",
    "FALLBACK_CURVE_COLORS",
    "GRID",
    "INK",
    "INK_2",
    "METHOD_COLORS",
    "SURFACE",
    "WATERFALL_PALETTE",
    "compute_spw_edge_mask",
    "display_name",
    "method_color",
    "place_header",
    "plot_baseline_mask_comparison",
    "plot_calibrated_spectrum",
    "plot_cluster_diagnostics",
    "plot_continuum_comparison",
    "plot_target_compare",
    "plot_per_antenna_spectra",
    "plot_rescued_band_comparison",
    "plot_roundtrip_waterfall",
    "plot_spectrum_before_after",
    "style_axis",
    "summarize_clusters",
]
