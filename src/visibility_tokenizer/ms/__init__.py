"""Single source of truth for Measurement Set I/O, safety, extraction, and flags.

All `casatools` / `casatasks` imports are lazy so importing `visibility_tokenizer.ms`
never initializes CASA.
"""

from __future__ import annotations

from .conventions import (
    STOKES_NAMES,
    baseline_query,
    keep_corr_indices,
    or_mask_into_flag,
    position_in_scan,
)
from .extract import RowMeta, extract_field_native, read_flag_cmd
from .flags import (
    accounting_from_masks,
    apply_mask_to_ms,
    compute_flag_accounting,
    read_flag_snapshot,
    read_flag_version,
)
from .io import (
    dd_to_spw_map,
    ms_antenna_names,
    ms_chan_freq,
    ms_corr_names,
    ms_dd_ids,
    ms_fields,
    ms_spw_nchan,
    verify_row_alignment,
)
from .safety import (
    DEFAULT_SCRATCH_PREFIX,
    check_scratch_path,
    restore_ms_flagbackup,
    save_ms_flagbackup,
)

__all__ = [
    "DEFAULT_SCRATCH_PREFIX",
    "STOKES_NAMES",
    "RowMeta",
    "accounting_from_masks",
    "apply_mask_to_ms",
    "baseline_query",
    "check_scratch_path",
    "compute_flag_accounting",
    "dd_to_spw_map",
    "extract_field_native",
    "keep_corr_indices",
    "ms_antenna_names",
    "ms_chan_freq",
    "ms_corr_names",
    "ms_dd_ids",
    "ms_fields",
    "ms_spw_nchan",
    "or_mask_into_flag",
    "position_in_scan",
    "read_flag_cmd",
    "read_flag_snapshot",
    "read_flag_version",
    "restore_ms_flagbackup",
    "save_ms_flagbackup",
    "verify_row_alignment",
]
