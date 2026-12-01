"""CASA baseline flaggers (`tfcrop` and `tfcrop + rflag`) behind the `MaskSet` contract.

Lazy-imports `casatasks` so importing this module never initializes CASA.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import MaskSet
from visibility_tokenizer.ms import (
    DEFAULT_SCRATCH_PREFIX,
    check_scratch_path,
    compute_flag_accounting,
    ms_dd_ids,
    read_flag_snapshot,
)


def _flagdata(**kwargs: Any) -> Any:
    from casatasks import flagdata

    return flagdata(**kwargs)


def _snapshot_masks(
    ms_str: str,
    field: int,
    dd_ids: list[int],
    out_dir: Path,
    label: str,
) -> dict[int, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    spw_files: dict[int, str] = {}
    for dd in dd_ids:
        snap = read_flag_snapshot(ms_str, dd, field=field)
        if snap is None:
            continue
        p = out_dir / f"spw{dd}_{label}.npy"
        np.save(p, snap.astype(bool, copy=False))
        spw_files[dd] = str(p.resolve())
    return spw_files


def run_tfcrop(
    ms: str | Path,
    field: int,
    out_dir: str | Path,
    *,
    dd_ids: Sequence[int] | None = None,
    cutoff: float = 4.0,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
    label: str = "tfcrop",
    unflag_first: bool = True,
) -> MaskSet:
    """Run CASA `tfcrop` on `DATA` of a scratch MS, save per-DDID parallel-hand
    masks (`spw{dd}_{label}.npy`), and return a `MaskSet`."""
    ms_str = check_scratch_path(ms, allow_prefix)
    field_i = int(field)
    target_dds = ms_dd_ids(ms_str, field=field_i) if dd_ids is None else [int(d) for d in dd_ids]
    outdir = Path(out_dir)

    if unflag_first:
        _flagdata(vis=ms_str, mode="unflag", field=str(field_i), flagbackup=False)

    _flagdata(
        vis=ms_str,
        mode="tfcrop",
        action="apply",
        field=str(field_i),
        datacolumn="data",
        timecutoff=float(cutoff),
        freqcutoff=float(cutoff),
        flagbackup=False,
    )

    spw_files = _snapshot_masks(ms_str, field_i, target_dds, outdir, label)
    accounting = compute_flag_accounting(ms_str, field_i, target_dds, label=label)
    mask_set = MaskSet(
        label=label,
        mask_dir=str(outdir.resolve()),
        spw_files=spw_files,
        accounting=accounting,
        provenance={
            "baseline": "casa_tfcrop",
            "ms": ms_str,
            "field": field_i,
            "cutoff": float(cutoff),
            "stage": "pre_cal",
        },
    )
    mask_set.write_json(outdir / f"{label}_maskset.json")
    return mask_set


def run_rflag(
    ms: str | Path,
    field: int,
    out_dir: str | Path,
    *,
    refant: str,
    dd_ids: Sequence[int] | None = None,
    tfcrop_cutoff: float = 4.0,
    gain_solint: str = "int",
    applymode: str = "calflagstrict",
    combine_spw_gain: bool = False,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
    label: str = "rflag",
    unflag_first: bool = True,
    cal_work_dir: str | Path | None = None,
    run_setjy_first: bool = True,
    standard: str = "Perley-Butler 2017",
) -> MaskSet:
    """Run CASA `tfcrop` -> preliminary `K/B/G/applycal` -> `rflag` on `residual`,
    save per-DDID parallel-hand masks (`spw{dd}_{label}.npy`), and return a `MaskSet`."""
    from visibility_tokenizer.eval.calibrate import run_kbg_chain, run_setjy

    ms_str = check_scratch_path(ms, allow_prefix)
    field_i = int(field)
    target_dds = ms_dd_ids(ms_str, field=field_i) if dd_ids is None else [int(d) for d in dd_ids]
    outdir = Path(out_dir)
    cal_dir = Path(cal_work_dir) if cal_work_dir is not None else outdir / f"{label}_pre_cal"
    cal_dir.mkdir(parents=True, exist_ok=True)

    if unflag_first:
        _flagdata(vis=ms_str, mode="unflag", field=str(field_i), flagbackup=False)

    if run_setjy_first:
        run_setjy(ms_str, field_i, standard=standard, usescratch=True)

    _flagdata(
        vis=ms_str,
        mode="tfcrop",
        action="apply",
        field=str(field_i),
        datacolumn="data",
        timecutoff=float(tfcrop_cutoff),
        freqcutoff=float(tfcrop_cutoff),
        flagbackup=False,
    )

    run_kbg_chain(
        ms_str,
        field_i,
        refant=refant,
        gain_solint=gain_solint,
        out_dir=cal_dir,
        label=f"{label}_pre",
        applymode=applymode,
        combine_spw_gain=combine_spw_gain,
    )
    pre_acc = compute_flag_accounting(ms_str, field_i, target_dds, label=f"{label}_pre")

    _flagdata(
        vis=ms_str,
        mode="rflag",
        action="apply",
        field=str(field_i),
        datacolumn="residual",
        flagbackup=False,
    )

    spw_files = _snapshot_masks(ms_str, field_i, target_dds, outdir, label)
    accounting = compute_flag_accounting(ms_str, field_i, target_dds, label=label)
    mask_set = MaskSet(
        label=label,
        mask_dir=str(outdir.resolve()),
        spw_files=spw_files,
        accounting=accounting,
        provenance={
            "baseline": "casa_tfcrop_rflag",
            "ms": ms_str,
            "field": field_i,
            "tfcrop_cutoff": float(tfcrop_cutoff),
            "refant": refant,
            "gain_solint": gain_solint,
            "applymode": applymode,
            "combine_spw_gain": bool(combine_spw_gain),
            "pre_rflag_parallel_hand_pct": pre_acc.parallel_hand_pct,
            "pre_rflag_all_corr_pct": pre_acc.all_corr_pct,
            "stage": "post_precal_residual",
        },
    )
    mask_set.write_json(outdir / f"{label}_maskset.json")
    return mask_set


__all__ = [
    "run_rflag",
    "run_tfcrop",
]
