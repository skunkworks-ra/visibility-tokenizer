"""Measurement Set metadata inspection and row-alignment verification.

Lazy-imports `casatools` so importing this module never triggers CASA startup.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .conventions import STOKES_NAMES, keep_corr_indices


def _casatools_table() -> Any:
    from casatools import table

    return table()


def dd_to_spw_map(
    ms: str | Path,
    dd_ids: Sequence[int] | None = None,
) -> dict[int, int]:
    """Map `DATA_DESC_ID -> SPECTRAL_WINDOW_ID` via the `DATA_DESCRIPTION`
    subtable.

    When `DATA_DESCRIPTION` has a populated `SPECTRAL_WINDOW_ID` column, every
    requested `dd_id` must be a valid row index (`0 <= dd_id < nrows`) or
    `ValueError` is raised. If `DATA_DESCRIPTION` or `SPECTRAL_WINDOW_ID` is
    absent (minimal synthetic MS), falls back to identity `{dd_id: dd_id}`.
    """
    ms_path = Path(ms)
    dd_table = ms_path / "DATA_DESCRIPTION"
    if dd_table.exists():
        tdd = _casatools_table()
        tdd.open(str(dd_table))
        try:
            if "SPECTRAL_WINDOW_ID" in tdd.colnames() and tdd.nrows() > 0:
                spw_ids = tdd.getcol("SPECTRAL_WINDOW_ID")
                ids = (
                    [int(d) for d in dd_ids]
                    if dd_ids is not None
                    else list(range(len(spw_ids)))
                )
                mapping: dict[int, int] = {}
                for d in ids:
                    if d < 0 or d >= len(spw_ids):
                        raise ValueError(
                            f"DATA_DESC_ID {d} out of range for DATA_DESCRIPTION "
                            f"(nrows={len(spw_ids)}) in {ms_path}"
                        )
                    mapping[d] = int(spw_ids[d])
                return mapping
        finally:
            tdd.close()

    if dd_ids is None:
        return {}
    mapping = {}
    for d in dd_ids:
        di = int(d)
        if di < 0:
            raise ValueError(f"DATA_DESC_ID must be >= 0, got {di}")
        mapping[di] = di
    return mapping


def ms_dd_ids(ms: str | Path, field: int | None = None) -> list[int]:
    """Sorted list of unique `DATA_DESC_ID`s present in `ms` (optionally for one `field`)."""
    t = _casatools_table()
    t.open(str(ms))
    sub = None
    try:
        if t.nrows() == 0:
            return []
        if field is not None:
            sub = t.query(f"FIELD_ID=={int(field)} && ANTENNA1!=ANTENNA2")
            if sub.nrows() == 0:
                return []
            return sorted(int(x) for x in np.unique(sub.getcol("DATA_DESC_ID")))
        return sorted(int(x) for x in np.unique(t.getcol("DATA_DESC_ID")))
    finally:
        if sub is not None:
            sub.close()
        t.close()


def ms_antenna_names(ms: str | Path) -> list[str]:
    """Antenna names in `ANTENNA` subtable row order."""
    t = _casatools_table()
    t.open(str(Path(ms) / "ANTENNA"))
    try:
        return [str(x) for x in t.getcol("NAME")]
    finally:
        t.close()


def ms_corr_names(ms: str | Path, dd_id: int) -> list[str]:
    """Correlation names for the kept parallel hands of `DATA_DESC_ID == dd_id`,
    resolved via `DATA_DESCRIPTION.POLARIZATION_ID` -> `POLARIZATION.CORR_TYPE`."""
    ms_path = Path(ms)
    di = int(dd_id)
    tdd = _casatools_table()
    tdd.open(str(ms_path / "DATA_DESCRIPTION"))
    try:
        if di < 0 or di >= tdd.nrows():
            raise ValueError(
                f"DATA_DESC_ID {di} out of range for DATA_DESCRIPTION "
                f"(nrows={tdd.nrows()}) in {ms_path}"
            )
        pol_id = int(tdd.getcell("POLARIZATION_ID", di))
    finally:
        tdd.close()

    tp = _casatools_table()
    tp.open(str(ms_path / "POLARIZATION"))
    try:
        if pol_id < 0 or pol_id >= tp.nrows():
            raise ValueError(
                f"POLARIZATION_ID {pol_id} out of range for POLARIZATION "
                f"(nrows={tp.nrows()}) in {ms_path}"
            )
        corr_type = [int(c) for c in np.asarray(tp.getcell("CORR_TYPE", pol_id)).ravel()]
    finally:
        tp.close()

    keep = keep_corr_indices(len(corr_type))
    return [STOKES_NAMES.get(corr_type[i], str(corr_type[i])) for i in keep]


def ms_chan_freq(ms: str | Path, dd_id: int) -> np.ndarray:
    """Channel center frequencies (Hz, 1D float64) for `DATA_DESC_ID == dd_id`,
    resolved through `DATA_DESCRIPTION.SPECTRAL_WINDOW_ID` -> `SPECTRAL_WINDOW.CHAN_FREQ`."""
    ms_path = Path(ms)
    spw_id = dd_to_spw_map(ms_path, [int(dd_id)])[int(dd_id)]
    tsw = _casatools_table()
    tsw.open(str(ms_path / "SPECTRAL_WINDOW"))
    try:
        if spw_id < 0 or spw_id >= tsw.nrows():
            raise ValueError(
                f"SPECTRAL_WINDOW_ID {spw_id} (from DATA_DESC_ID {dd_id}) out of range "
                f"for SPECTRAL_WINDOW (nrows={tsw.nrows()}) in {ms_path}"
            )
        return np.asarray(tsw.getcell("CHAN_FREQ", spw_id), dtype=np.float64).ravel()
    finally:
        tsw.close()


def ms_spw_nchan(
    ms: str | Path,
    dd_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Return a 1D `int64` array of channel counts per `DATA_DESC_ID` (never a scalar).

    Resolves each `DATA_DESC_ID` through `DATA_DESCRIPTION.SPECTRAL_WINDOW_ID`
    into `SPECTRAL_WINDOW` (`NUM_CHAN` or `len(CHAN_FREQ)`).
    """
    ms_path = Path(ms)
    target_dds = ms_dd_ids(ms_path) if dd_ids is None else [int(d) for d in dd_ids]
    if not target_dds:
        return np.array([], dtype=np.int64)

    dd_spw = dd_to_spw_map(ms_path, target_dds)
    tsw = _casatools_table()
    tsw.open(str(ms_path / "SPECTRAL_WINDOW"))
    try:
        has_num_chan = "NUM_CHAN" in tsw.colnames()
        nchans: list[int] = []
        for dd in target_dds:
            spw_id = dd_spw[dd]
            if spw_id < 0 or spw_id >= tsw.nrows():
                raise ValueError(
                    f"SPECTRAL_WINDOW_ID {spw_id} (from DATA_DESC_ID {dd}) out of range "
                    f"for SPECTRAL_WINDOW (nrows={tsw.nrows()}) in {ms_path}"
                )
            if has_num_chan:
                nchans.append(int(tsw.getcell("NUM_CHAN", spw_id)))
            else:
                nchans.append(int(np.asarray(tsw.getcell("CHAN_FREQ", spw_id)).size))
        return np.asarray(nchans, dtype=np.int64)
    finally:
        tsw.close()


def ms_fields(ms: str | Path) -> list[dict[str, Any]]:
    """Discover all fields present in `ms` with row counts, scans, and DDIDs.

    Returns a list of dicts sorted by `field_id`:
    `{"field_id", "field_name", "nrows", "dd_ids", "scans"}`.
    """
    ms_path = Path(ms)
    field_names: list[str] = []
    if (ms_path / "FIELD").exists():
        tf = _casatools_table()
        tf.open(str(ms_path / "FIELD"))
        try:
            if "NAME" in tf.colnames() and tf.nrows() > 0:
                field_names = [str(x) for x in tf.getcol("NAME")]
        finally:
            tf.close()

    t = _casatools_table()
    t.open(str(ms_path))
    try:
        if t.nrows() == 0:
            return []
        fids = np.asarray(t.getcol("FIELD_ID"), dtype=np.int64)
        a1 = np.asarray(t.getcol("ANTENNA1"), dtype=np.int64)
        a2 = np.asarray(t.getcol("ANTENNA2"), dtype=np.int64)
        dds = np.asarray(t.getcol("DATA_DESC_ID"), dtype=np.int64)
        scans = (
            np.asarray(t.getcol("SCAN_NUMBER"), dtype=np.int64)
            if "SCAN_NUMBER" in t.colnames()
            else np.zeros_like(fids)
        )
    finally:
        t.close()

    cross = a1 != a2
    out: list[dict[str, Any]] = []
    for fid in sorted(int(x) for x in np.unique(fids)):
        sel = (fids == fid) & cross
        name = field_names[fid] if 0 <= fid < len(field_names) else f"field{fid}"
        out.append(
            {
                "field_id": fid,
                "field_name": name,
                "nrows": int(sel.sum()),
                "dd_ids": sorted(int(x) for x in np.unique(dds[sel])) if sel.any() else [],
                "scans": sorted(int(x) for x in np.unique(scans[sel])) if sel.any() else [],
            }
        )
    return out


def verify_row_alignment(
    sub: Any,
    meta: Mapping[str, Any],
    dd_id: int,
    label: str = "",
) -> None:
    """Verify exact row-for-row alignment of a queried MS subtable against
    extracted metadata (`time`, `ant1`, `ant2`). Raises `ValueError` on mismatch."""
    n_ms = int(sub.nrows())
    n_meta = int(len(meta["time"]))
    src = f" ({label})" if label else ""
    if n_ms != n_meta:
        raise ValueError(
            f"dd {dd_id}: MS selection has {n_ms} rows vs {n_meta} in metadata{src}; not aligned"
        )
    for col, key in (("TIME", "time"), ("ANTENNA1", "ant1"), ("ANTENNA2", "ant2")):
        ms_col = np.asarray(sub.getcol(col))
        meta_col = np.asarray(meta[key])
        if not np.array_equal(ms_col, meta_col):
            raise ValueError(f"dd {dd_id}: {col} differs from metadata{src}; not aligned")


__all__ = [
    "dd_to_spw_map",
    "ms_antenna_names",
    "ms_chan_freq",
    "ms_corr_names",
    "ms_dd_ids",
    "ms_fields",
    "ms_spw_nchan",
    "verify_row_alignment",
]
