"""Pure-NumPy Measurement Set row, correlation, and flag-OR conventions.

Zero CASA imports: safe to import in `dev`, `ms`, and `bench` environments.
"""

from __future__ import annotations

import numpy as np

# MeasurementSet v2 standard Stokes enum codes (casacore Stokes::StokesTypes)
STOKES_NAMES: dict[int, str] = {
    1: "I",
    2: "Q",
    3: "U",
    4: "V",
    5: "RR",
    6: "RL",
    7: "LR",
    8: "LL",
    9: "XX",
    10: "XY",
    11: "YX",
    12: "YY",
}


def baseline_query(dd_id: int, field: int | None = None) -> str:
    """TaQL query selecting cross-correlation rows for one `DATA_DESC_ID`
    (and optional `FIELD_ID`) in canonical row order."""
    q = f"DATA_DESC_ID=={int(dd_id)} && ANTENNA1!=ANTENNA2"
    if field is not None:
        q += f" && FIELD_ID=={int(field)}"
    return q


def keep_corr_indices(ncorr: int) -> list[int]:
    """Parallel hands `[0, ncorr - 1]` for a 4-correlation MS; all correlations
    when `ncorr != 4` (e.g. 2-correlation parallel-hand MS or Stokes-I)."""
    nc = int(ncorr)
    if nc < 1:
        raise ValueError(f"ncorr must be >= 1, got {ncorr}")
    return [0, nc - 1] if nc == 4 else list(range(nc))


def or_mask_into_flag(fl: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """OR a `(nrow, npol, nchan)` boolean mask into an existing
    `(ncorr, nchan, nrow)` CASA `FLAG` array on the kept parallel hands, then
    carry parallel-hand flags to any cross hands (matching CASA `extendpols`).

    Returns a new boolean array without mutating `fl`.
    """
    fl_arr = np.asarray(fl)
    mask_arr = np.asarray(mask)
    if fl_arr.ndim != 3:
        raise ValueError(f"FLAG must be 3D (ncorr, nchan, nrow), got shape {fl_arr.shape}")
    if mask_arr.ndim != 3:
        raise ValueError(f"mask must be 3D (nrow, npol, nchan), got shape {mask_arr.shape}")
    if mask_arr.dtype != np.bool_:
        raise TypeError(f"mask must have bool dtype, got {mask_arr.dtype}")

    ncorr, nchan, nrow = fl_arr.shape
    keep = keep_corr_indices(ncorr)
    expected = (nrow, len(keep), nchan)
    if mask_arr.shape != expected:
        raise ValueError(
            f"mask shape {mask_arr.shape} does not match FLAG shape {fl_arr.shape} "
            f"(expected {expected})"
        )

    add = np.transpose(mask_arr, (1, 2, 0))  # (npol, nchan, nrow)
    new = np.array(fl_arr, dtype=bool, copy=True)
    for j, c in enumerate(keep):
        new[c] |= add[j]
    if ncorr == 4:
        both = new[keep[0]] | new[keep[1]]
        for c in range(ncorr):
            if c not in keep:
                new[c] |= both
    return new


def position_in_scan(scan: np.ndarray, time: np.ndarray) -> np.ndarray:
    """0-based index of each row's integration within its own scan."""
    scan_arr = np.asarray(scan)
    time_arr = np.asarray(time)
    pos = np.empty(time_arr.size, dtype=np.int64)
    for sc in np.unique(scan_arr):
        m = scan_arr == sc
        _, inv = np.unique(time_arr[m], return_inverse=True)
        pos[m] = inv
    return pos


__all__ = [
    "STOKES_NAMES",
    "baseline_query",
    "keep_corr_indices",
    "or_mask_into_flag",
    "position_in_scan",
]
