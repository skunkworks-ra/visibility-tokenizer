"""Row-alignment verified FLAG read/write (`FLAG_ROW`-aware) and unified flag accounting.

Lazy-imports `casatools`/`casatasks`. `accounting_from_masks` is pure NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import FlagAccounting

from .conventions import baseline_query, keep_corr_indices, or_mask_into_flag
from .io import ms_dd_ids, verify_row_alignment
from .safety import DEFAULT_SCRATCH_PREFIX, check_scratch_path, save_ms_flagbackup


def _casatools_table() -> Any:
    from casatools import table

    return table()


def read_flag_snapshot(
    ms: str | Path,
    dd_id: int,
    field: int | None = None,
) -> np.ndarray | None:
    """Read `FLAG` for one `(dd_id, field)` baseline selection, kept parallel
    hands only, as `(nrow, npol, nchan)` bool, folding in `FLAG_ROW` when present.

    Returns `None` if the selection has zero rows.
    """
    t = _casatools_table()
    t.open(str(ms))
    sub = None
    try:
        sub = t.query(baseline_query(dd_id, field=field))
        if sub.nrows() == 0:
            return None
        ncorr = int(sub.getcell("FLAG", 0).shape[0])
        keep = keep_corr_indices(ncorr)
        fl = sub.getcol("FLAG")[keep]  # (npol, nchan, nrow)
        out = np.transpose(np.asarray(fl, dtype=bool), (2, 0, 1))
        if "FLAG_ROW" in sub.colnames():
            fr = np.asarray(sub.getcol("FLAG_ROW"), dtype=bool)
            out = out | fr[:, None, None]
        return out
    finally:
        if sub is not None:
            sub.close()
        t.close()


def read_flag_version(
    ms: str | Path,
    dd_id: int,
    version: str,
    meta: Mapping[str, Any],
    field: int | None = None,
) -> np.ndarray:
    """Read `<ms>.flagversions/flags.<version>` for one `(dd_id, field)`
    baseline selection, verified row-for-row against `meta`, kept parallel hands
    only, as `(nrow, npol, nchan)` bool (`FLAG_ROW`-aware)."""
    ms_str = str(ms)
    t = _casatools_table()
    t.open(ms_str)
    sub = None
    try:
        sub = t.query(baseline_query(dd_id, field=field))
        verify_row_alignment(sub, meta, dd_id, label=f"{ms_str} field {field}")
        rows = sub.rownumbers()
    finally:
        if sub is not None:
            sub.close()
        t.close()

    tf = _casatools_table()
    tf.open(f"{ms_str}.flagversions/flags.{version}")
    sel = None
    try:
        sel = tf.selectrows(rows)
        fl = sel.getcol("FLAG")  # (ncorr, nchan, nrow)
        out = np.transpose(np.asarray(fl[keep_corr_indices(fl.shape[0])], dtype=bool), (2, 0, 1))
        if "FLAG_ROW" in sel.colnames():
            fr = np.asarray(sel.getcol("FLAG_ROW"), dtype=bool)
            out = out | fr[:, None, None]
    finally:
        if sel is not None:
            sel.close()
        tf.close()
    return out


def accounting_from_masks(
    label: str,
    masks: Mapping[int, np.ndarray],
    *,
    live_masks: Mapping[int, np.ndarray] | None = None,
) -> FlagAccounting:
    """Pure-NumPy `FlagAccounting` computed directly from per-DDID parallel-hand
    boolean masks `(nrow, npol, nchan)`."""
    par_flagged = 0
    par_total = 0
    per_spw_par: dict[int, float] = {}
    live_flagged = 0 if live_masks is not None else None
    live_total = 0 if live_masks is not None else None

    for dd in sorted(int(k) for k in masks.keys()):
        m = np.asarray(masks[dd], dtype=bool)
        nf = int(m.sum())
        nt = int(m.size)
        par_flagged += nf
        par_total += nt
        per_spw_par[dd] = (100.0 * nf / nt) if nt > 0 else 0.0
        if live_masks is not None and dd in live_masks:
            lm = np.asarray(live_masks[dd], dtype=bool)
            assert live_flagged is not None and live_total is not None
            live_flagged += int((m & lm).sum())
            live_total += int(lm.sum())

    par_pct = (100.0 * par_flagged / par_total) if par_total > 0 else 0.0
    live_pct = (
        (100.0 * live_flagged / live_total)
        if live_flagged is not None and live_total is not None and live_total > 0
        else None
    )
    return FlagAccounting(
        label=str(label),
        parallel_hand_flagged=par_flagged,
        parallel_hand_total=par_total,
        parallel_hand_pct=par_pct,
        all_corr_flagged=None,
        all_corr_total=None,
        all_corr_pct=None,
        live_flagged=live_flagged,
        live_total=live_total,
        live_pct=live_pct,
        per_spw_parallel_pct=per_spw_par,
        per_spw_all_corr_pct={},
    )


def compute_flag_accounting(
    ms: str | Path,
    field: int,
    dd_ids: Sequence[int] | None = None,
    *,
    label: str = "ms",
) -> FlagAccounting:
    """Compute exact `FLAG_ROW`-aware `FlagAccounting` for `(ms, field, dd_ids)`
    reporting BOTH `parallel_hand_pct` and `all_corr_pct` (and per-DDID splits)."""
    ms_str = str(ms)
    target_dds = ms_dd_ids(ms_str, field=field) if dd_ids is None else [int(d) for d in dd_ids]

    par_flagged = 0
    par_total = 0
    all_flagged = 0
    all_total = 0
    per_spw_par: dict[int, float] = {}
    per_spw_all: dict[int, float] = {}

    t = _casatools_table()
    t.open(ms_str)
    try:
        for dd in target_dds:
            sub = t.query(baseline_query(dd, field=field))
            try:
                if sub.nrows() == 0:
                    per_spw_par[dd] = 0.0
                    per_spw_all[dd] = 0.0
                    continue
                fl = np.asarray(sub.getcol("FLAG"), dtype=bool)  # (ncorr, nchan, nrow)
                if "FLAG_ROW" in sub.colnames():
                    fr = np.asarray(sub.getcol("FLAG_ROW"), dtype=bool)
                    fl = fl | fr[None, None, :]
                keep = keep_corr_indices(fl.shape[0])
                fl_par = fl[keep]

                pf, pt = int(fl_par.sum()), int(fl_par.size)
                af, at = int(fl.sum()), int(fl.size)
                par_flagged += pf
                par_total += pt
                all_flagged += af
                all_total += at
                per_spw_par[dd] = (100.0 * pf / pt) if pt > 0 else 0.0
                per_spw_all[dd] = (100.0 * af / at) if at > 0 else 0.0
            finally:
                sub.close()
    finally:
        t.close()

    return FlagAccounting(
        label=str(label),
        parallel_hand_flagged=par_flagged,
        parallel_hand_total=par_total,
        parallel_hand_pct=(100.0 * par_flagged / par_total) if par_total > 0 else 0.0,
        all_corr_flagged=all_flagged,
        all_corr_total=all_total,
        all_corr_pct=(100.0 * all_flagged / all_total) if all_total > 0 else 0.0,
        per_spw_parallel_pct=per_spw_par,
        per_spw_all_corr_pct=per_spw_all,
    )


def apply_mask_to_ms(
    ms: str | Path,
    mask_source: str | Path | Mapping[int, np.ndarray],
    dd_ids: Sequence[int] | None = None,
    *,
    field: int | None = None,
    native_dir: str | Path | None = None,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
    pattern: str = "spw{dd}_vistok.npy",
    clear_first: bool = False,
    backup_version: str | None = None,
    dry_run: bool = False,
) -> dict[int, tuple[int, int, int]]:
    """Write per-`DATA_DESC_ID` boolean masks `(nrow, npol, nchan)` into `FLAG`
    (and update `FLAG_ROW` when present) on a scratch MS.

    - Refuses paths outside `allow_prefix` unconditionally (even on `dry_run`).
    - Supports `mask_source` as either a directory of `.npy` files (formatted
      with `pattern.format(dd=d, spw=d)`) or an in-memory `Mapping[int, np.ndarray]`.
    - Performs an atomic read-only pre-flight check (shape, dtype, row count,
      and `(TIME, ANTENNA1, ANTENNA2)` alignment against `native_dir` when
      provided) across ALL target `dd_ids` before any backup or write.
    - `FLAG_ROW`-aware on both read and write: folds `FLAG_ROW` into `orig_fl`
      before OR-ing, and writes `FLAG_ROW = np.all(new_fl, axis=(0, 1))`.
    - When `clear_first=True`, clears `FLAG` ONLY on the selected `(dd_id, field)`
      cross-correlation rows.

    Returns `{dd_id: (newly_flagged, total_flagged, total_px)}`.
    """
    ms_str = check_scratch_path(ms, allow_prefix)

    loaded: list[tuple[int, np.ndarray]] = []
    if isinstance(mask_source, Mapping):
        target_dds = (
            [int(d) for d in dd_ids]
            if dd_ids is not None
            else sorted(int(k) for k in mask_source.keys())
        )
        for d in target_dds:
            if d not in mask_source:
                raise KeyError(f"dd {d} not found in mask_source mapping")
            loaded.append((d, np.asarray(mask_source[d])))
    else:
        md = Path(mask_source)
        if not md.is_dir():
            raise FileNotFoundError(f"mask_source directory not found: {md}")
        target_dds = ms_dd_ids(ms_str, field=field) if dd_ids is None else [int(d) for d in dd_ids]
        for d in target_dds:
            p = md / pattern.format(dd=d, spw=d)
            if not p.exists():
                continue
            loaded.append((d, np.load(p)))

    # Atomic read-only pre-flight validation across all target dd_ids
    for d, m in loaded:
        if m.ndim != 3:
            raise ValueError(f"dd {d}: mask must be 3D (nrow, npol, nchan), got {m.shape}")
        if m.dtype != np.bool_:
            raise TypeError(f"dd {d}: mask must have bool dtype, got {m.dtype}")
        t = _casatools_table()
        t.open(ms_str, nomodify=True)
        sub = None
        try:
            sub = t.query(baseline_query(d, field=field))
            if sub.nrows() != m.shape[0]:
                raise ValueError(
                    f"dd {d}: mask has {m.shape[0]} rows vs {sub.nrows()} in MS; not aligned"
                )
            if sub.nrows() > 0:
                cell = sub.getcell("FLAG", 0)
                ncorr, nchan = int(cell.shape[0]), int(cell.shape[1])
                expected = (int(sub.nrows()), len(keep_corr_indices(ncorr)), nchan)
                if m.shape != expected:
                    raise ValueError(
                        f"dd {d}: mask shape {m.shape} does not match MS FLAG "
                        f"expected shape {expected}"
                    )
            if native_dir is not None:
                meta = np.load(Path(native_dir) / f"spw{d}_meta.npz")
                verify_row_alignment(sub, meta, d, label=str(native_dir))
        finally:
            if sub is not None:
                sub.close()
            t.close()

    if backup_version is not None and not dry_run:
        save_ms_flagbackup(ms_str, version_name=backup_version, allow_prefix=allow_prefix)

    stats: dict[int, tuple[int, int, int]] = {}
    for d, m in loaded:
        t = _casatools_table()
        t.open(ms_str, nomodify=dry_run)
        sub = None
        try:
            sub = t.query(baseline_query(d, field=field))
            if sub.nrows() == 0:
                stats[d] = (0, 0, 0)
                continue
            orig_fl = np.asarray(sub.getcol("FLAG"), dtype=bool)
            has_flag_row = "FLAG_ROW" in sub.colnames()
            if has_flag_row:
                orig_fr = np.asarray(sub.getcol("FLAG_ROW"), dtype=bool)
                orig_fl = orig_fl | orig_fr[None, None, :]
            base_fl = np.zeros_like(orig_fl, dtype=bool) if clear_first else orig_fl
            new_fl = or_mask_into_flag(base_fl, m)
            if not dry_run:
                sub.putcol("FLAG", new_fl)
                if has_flag_row:
                    sub.putcol("FLAG_ROW", np.all(new_fl, axis=(0, 1)))
            newly = int(new_fl.sum()) if clear_first else int(new_fl.sum() - orig_fl.sum())
            stats[d] = (newly, int(new_fl.sum()), int(new_fl.size))
        finally:
            if sub is not None:
                sub.close()
            t.close()
    return stats


__all__ = [
    "accounting_from_masks",
    "apply_mask_to_ms",
    "compute_flag_accounting",
    "read_flag_snapshot",
    "read_flag_version",
]
