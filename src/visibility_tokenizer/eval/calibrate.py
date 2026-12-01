"""Per-mask calibration benchmark (`setjy` upfront -> `K -> B -> G -> applycal`)
with strict per-mask fault isolation and `FLAG_ROW`-aware streaming spectra.

NEVER imports `viz/`, `matplotlib`, `encoder/`, or `flagger/`.
Lazy-imports `casatools` / `casatasks`.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import CalibrationResult, FlagAccounting, MaskSet
from visibility_tokenizer.ms import (
    DEFAULT_SCRATCH_PREFIX,
    apply_mask_to_ms,
    baseline_query,
    check_scratch_path,
    compute_flag_accounting,
    dd_to_spw_map,
    keep_corr_indices,
    ms_antenna_names,
    ms_chan_freq,
    ms_dd_ids,
    ms_spw_nchan,
)

from .spectrum import bandpass_smoothness_rms, compute_ratio_metrics, edge_mask


def _casatools_table() -> Any:
    from casatools import table

    return table()


def _flagdata(**kwargs: Any) -> Any:
    from casatasks import flagdata

    return flagdata(**kwargs)


def _available_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 2 * 1024**3


def _safe_nanmedian_2d(arr: np.ndarray) -> np.ndarray:
    """Warning-free median over axes (0, 2) of a 3D `(npol, nchan, nrow)` array."""
    nchan = arr.shape[1]
    out = np.full(nchan, np.nan, dtype=np.float64)
    if arr.shape[0] == 0 or arr.shape[2] == 0:
        return out
    flat = np.transpose(arr, (1, 0, 2)).reshape(nchan, -1)
    for c in range(nchan):
        row = flat[c]
        fin = row[np.isfinite(row)]
        if fin.size > 0:
            out[c] = float(np.median(fin))
    return out


def _gain_spwmap(ms: str, gt: str) -> list[int]:
    """Map every MS spectral window onto the combined solution SPW in `gt`."""
    tsw = _casatools_table()
    tsw.open(f"{ms}/SPECTRAL_WINDOW")
    try:
        n_spw = int(tsw.nrows())
    finally:
        tsw.close()

    tg = _casatools_table()
    tg.open(gt)
    try:
        nrows = int(tg.nrows())
        spw_col = tg.getcol("SPECTRAL_WINDOW_ID") if nrows > 0 else []
    finally:
        tg.close()
    if nrows == 0:
        return []
    target = int(min(spw_col))
    return [target] * n_spw


def run_setjy(
    ms: str | Path,
    field: int,
    *,
    standard: str = "Perley-Butler 2017",
    usescratch: bool = True,
) -> None:
    """Populate `MODEL_DATA` via `casatasks.setjy` once upfront independently."""
    from casatasks import setjy

    setjy(
        vis=str(ms),
        field=str(int(field)),
        standard=standard,
        usescratch=bool(usescratch),
    )


def run_kbg_chain(
    ms: str | Path,
    field: int,
    refant: str,
    gain_solint: str,
    out_dir: str | Path,
    label: str,
    *,
    applymode: str = "calflagstrict",
    combine_spw_gain: bool = False,
) -> tuple[str, str, str]:
    """Run `K (delay) -> B (bandpass) -> G (gain) -> applycal` on `ms` without
    re-running `setjy`. Returns `(kt, bt, gt)` caltable paths."""
    from casatasks import applycal, bandpass, gaincal

    ms_str = str(ms)
    field_s = str(int(field))
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    kt = str(outdir / f"delay_{label}.K")
    bt = str(outdir / f"bandpass_{label}.B")
    gt = str(outdir / f"gain_{label}.G")
    for p in (kt, bt, gt):
        shutil.rmtree(p, ignore_errors=True)

    gaincal(
        vis=ms_str,
        caltable=kt,
        field=field_s,
        gaintype="K",
        solint="inf",
        combine="scan",
        refant=refant,
        minsnr=3.0,
    )
    bandpass(
        vis=ms_str,
        caltable=bt,
        field=field_s,
        solint="inf",
        combine="scan",
        refant=refant,
        solnorm=False,
        minsnr=3.0,
        gaintable=[kt],
    )
    gaincal(
        vis=ms_str,
        caltable=gt,
        field=field_s,
        gaintype="G",
        calmode="ap",
        solint=gain_solint,
        combine="spw" if combine_spw_gain else "",
        refant=refant,
        minsnr=3.0,
        gaintable=[kt, bt],
    )
    spwmap = [[], [], _gain_spwmap(ms_str, gt)] if combine_spw_gain else []
    applycal(
        vis=ms_str,
        field=field_s,
        gaintable=[kt, bt, gt],
        spwmap=spwmap,
        applymode=applymode,
        flagbackup=False,
    )
    return kt, bt, gt


def chan_median(
    ms: str | Path,
    field: int,
    dd_ids: Sequence[int],
    column: str,
    ants: Sequence[int],
    max_chunk_mb: int = 256,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """`FLAG_ROW`-aware streaming median `|column|` per channel over unflagged
    parallel-hand pixels, for the array and per antenna."""
    ms_str = str(ms)
    budget = min(
        int(max_chunk_mb) * 1024 * 1024,
        max(64 * 1024 * 1024, _available_ram_bytes() // 16),
    )
    med: list[np.ndarray] = []
    by_ant: dict[int, list[np.ndarray]] = {int(a): [] for a in ants}

    t = _casatools_table()
    t.open(ms_str)
    for col_cap, nbytes in ((column, 64 * 1024 * 1024), ("FLAG", 32 * 1024 * 1024)):
        if hasattr(t, "setmaxcachesize"):
            try:
                t.setmaxcachesize(col_cap, nbytes)
            except RuntimeError:
                pass
    try:
        has_col = column in t.colnames()
        for d in dd_ids:
            nchan_d = int(ms_chan_freq(ms_str, int(d)).size)
            if not has_col:
                med.append(np.full(nchan_d, np.nan, dtype=np.float64))
                for a in by_ant:
                    by_ant[a].append(np.full(nchan_d, np.nan, dtype=np.float64))
                continue

            sub = t.query(baseline_query(int(d), field=field))
            try:
                nrow = int(sub.nrows())
                if nrow == 0:
                    med.append(np.full(nchan_d, np.nan, dtype=np.float64))
                    for a in by_ant:
                        by_ant[a].append(np.full(nchan_d, np.nan, dtype=np.float64))
                    continue

                ncorr, nchan = (int(x) for x in sub.getcell(column, 0).shape)
                keep = keep_corr_indices(ncorr)
                fr = (
                    np.asarray(sub.getcol("FLAG_ROW"), dtype=bool)
                    if "FLAG_ROW" in sub.colnames()
                    else None
                )
                a1 = np.asarray(sub.getcol("ANTENNA1"), dtype=np.int64)
                a2 = np.asarray(sub.getcol("ANTENNA2"), dtype=np.int64)
                ant_rows = {
                    int(a): np.flatnonzero((a1 == a) | (a2 == a)) for a in by_ant
                }

                bytes_per_chan = max(1, nrow * ncorr * 24)
                chan_chunk = max(1, min(nchan, budget // bytes_per_chan))
                spw_med = np.full(nchan, np.nan, dtype=np.float64)
                spw_ant = {
                    int(a): np.full(nchan, np.nan, dtype=np.float64) for a in by_ant
                }
                nan32 = np.float32(np.nan)
                has_slice = hasattr(sub, "getcolslice")

                for c0 in range(0, nchan, chan_chunk):
                    c1 = min(c0 + chan_chunk, nchan)
                    if has_slice and chan_chunk < nchan:
                        raw_d = sub.getcolslice(
                            column, [0, c0], [ncorr - 1, c1 - 1], [1, 1]
                        )
                        raw_f = sub.getcolslice(
                            "FLAG", [0, c0], [ncorr - 1, c1 - 1], [1, 1]
                        )
                    else:
                        raw_d = sub.getcol(column)[:, c0:c1, :]
                        raw_f = sub.getcol("FLAG")[:, c0:c1, :]
                    data = np.abs(raw_d).astype(np.float32, copy=False)
                    fl = np.asarray(raw_f, dtype=bool)
                    del raw_d, raw_f
                    if fr is not None:
                        fl = fl | fr[None, None, :]
                    dm = np.where(fl[keep], nan32, data[keep])
                    del data, fl
                    spw_med[c0:c1] = _safe_nanmedian_2d(dm)
                    for a, idx in ant_rows.items():
                        if idx.size:
                            spw_ant[a][c0:c1] = _safe_nanmedian_2d(dm[:, :, idx])
                    del dm
            finally:
                sub.close()

            med.append(spw_med)
            for a in by_ant:
                by_ant[a].append(spw_ant[a])
    finally:
        t.close()

    if not med:
        empty = np.array([], dtype=np.float64)
        return empty, {a: empty.copy() for a in by_ant}
    return np.concatenate(med), {a: np.concatenate(v) for a, v in by_ant.items()}


def measure_bandpass_smoothness(
    bp_table: str | Path,
    *,
    channel_select_by_spw: Mapping[int, np.ndarray] | None = None,
) -> float | None:
    """Measure normalized 2nd-difference RMS of `|B(nu)|` from a CASA bandpass table.

    Returns `None` if the table is missing, empty, or has no valid triplets.
    """
    bp_path = Path(bp_table)
    if not bp_path.exists():
        return None
    t = _casatools_table()
    t.open(str(bp_path))
    try:
        if t.nrows() == 0 or "CPARAM" not in t.colnames():
            return None
        spw_col = np.asarray(t.getcol("SPECTRAL_WINDOW_ID"), dtype=np.int64)
        rms_vals: list[float] = []
        for spw_id in sorted(int(s) for s in np.unique(spw_col)):
            if channel_select_by_spw is not None and spw_id not in channel_select_by_spw:
                continue
            rows = np.flatnonzero(spw_col == spw_id).tolist()
            sel = t.selectrows(rows)
            try:
                cp = np.asarray(sel.getcol("CPARAM"))  # (npol, nchan, nrow)
                fl = (
                    np.asarray(sel.getcol("FLAG"), dtype=bool)
                    if "FLAG" in sel.colnames()
                    else np.zeros(cp.shape, dtype=bool)
                )
            finally:
                sel.close()
            # Move channel axis to the last dimension: (npol, nrow, nchan)
            cp_ch = np.transpose(cp, (0, 2, 1))
            fl_ch = np.transpose(fl, (0, 2, 1))
            ch_sel = (
                channel_select_by_spw[spw_id]
                if channel_select_by_spw is not None
                else None
            )
            val = bandpass_smoothness_rms(cp_ch, flagged=fl_ch, channel_select=ch_sel)
            if np.isfinite(val):
                rms_vals.append(val)
        if not rms_vals:
            return None
        return float(np.sqrt(np.mean(np.square(rms_vals))))
    finally:
        t.close()


def _apply_mask_entry(
    ms_str: str,
    field_i: int,
    dd_ids: list[int],
    label: str,
    spec: Any,
    *,
    native_dir: str | Path | None,
    allow_prefix: str | Path,
    refant: str,
    gain_solint: str,
    applymode: str,
    combine_spw_gain: bool,
    tfcrop_cutoff: float,
    outdir: Path,
) -> None:
    """Apply one mask specification onto an already-unflagged scratch MS."""
    if spec is None or label == "none":
        return

    if isinstance(spec, MaskSet):
        masks_map = {int(dd): np.load(p) for dd, p in spec.spw_files.items() if int(dd) in dd_ids}
        apply_mask_to_ms(
            ms_str,
            masks_map,
            dd_ids=list(masks_map.keys()),
            field=field_i,
            native_dir=native_dir,
            allow_prefix=allow_prefix,
        )
        return

    if isinstance(spec, Mapping):
        apply_mask_to_ms(
            ms_str,
            spec,
            dd_ids=dd_ids,
            field=field_i,
            native_dir=native_dir,
            allow_prefix=allow_prefix,
        )
        return

    if isinstance(spec, (str, Path)):
        s_str = str(spec)
        if s_str == "none":
            return
        if s_str == "tfcrop":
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
            return
        if s_str == "rflag":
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
                out_dir=outdir,
                label="rflag_pre",
                applymode=applymode,
                combine_spw_gain=combine_spw_gain,
            )
            _flagdata(
                vis=ms_str,
                mode="rflag",
                action="apply",
                field=str(field_i),
                datacolumn="residual",
                flagbackup=False,
            )
            return
        p = Path(s_str)
        if p.is_dir():
            # Try `spw{dd}_{label}.npy` first, then legacy `spw{dd}_clusters.npy`
            pat = (
                f"spw{{dd}}_{label}.npy"
                if any((p / f"spw{d}_{label}.npy").exists() for d in dd_ids)
                else "spw{dd}_clusters.npy"
            )
            apply_mask_to_ms(
                ms_str,
                p,
                dd_ids=dd_ids,
                field=field_i,
                native_dir=native_dir,
                allow_prefix=allow_prefix,
                pattern=pat,
            )
            return
        raise ValueError(f"mask spec for {label!r} is neither a known mode nor a directory: {spec!r}")

    raise TypeError(f"unsupported mask spec type for {label!r}: {type(spec).__name__}")


def calibrate_masks(
    ms: str | Path,
    field: int,
    masks: Mapping[str, Any],
    *,
    refant: str,
    out_dir: str | Path,
    dd_ids: Sequence[int] | None = None,
    native_dir: str | Path | None = None,
    gain_solint: str = "int",
    applymode: str = "calflagstrict",
    combine_spw_gain: bool = False,
    tfcrop_cutoff: float = 4.0,
    trim_edge: int = 8,
    run_setjy_upfront: bool = True,
    standard: str = "Perley-Butler 2017",
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
) -> tuple[dict[str, CalibrationResult], Path]:
    """Run apples-to-apples calibration across named masks on a scratch MS.

    1. Runs `setjy` ONCE upfront independently (when `run_setjy_upfront=True`),
       so `MODEL_DATA` is always present even if an early mask fails.
    2. For each `(label, spec)` in `masks` (`none`, `tfcrop`, `rflag`,
       `aoflagger`, `vistok`, etc.), unflags `field`, applies the mask, records
       pre-cal `FlagAccounting`, runs `K -> B -> G -> applycal`, records
       post-cal `FlagAccounting`, measures `CORRECTED_DATA` median spectrum and
       bandpass smoothness.
    3. Per-mask fault isolation: catches BOTH `RuntimeError` and `ValueError`,
       returning `CalibrationResult(label=label, ok=False, error=str(exc), ...)`
       without aborting other masks.

    Writes `spectra.npz` and per-mask JSON under `out_dir`.
    Returns `(results_by_label, spectra_path)`.
    """
    ms_str = check_scratch_path(ms, allow_prefix)
    field_i = int(field)
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    target_dds = ms_dd_ids(ms_str, field=field_i) if dd_ids is None else [int(d) for d in dd_ids]
    dd_spw = dd_to_spw_map(ms_str, target_dds)
    spw_nchan = ms_spw_nchan(ms_str, target_dds)
    freq_parts = [ms_chan_freq(ms_str, d) / 1e9 for d in target_dds]
    freq = (
        np.concatenate(freq_parts).astype(np.float64)
        if freq_parts
        else np.array([], dtype=np.float64)
    )
    edge = edge_mask(freq.size, trim_edge=trim_edge, spw_nchan=spw_nchan)
    names = ms_antenna_names(ms_str)
    ants = list(range(len(names)))

    # 1. Unflag and measure uncorrected reference + run setjy upfront independently
    _flagdata(vis=ms_str, mode="unflag", field=str(field_i), flagbackup=False)
    raw, raw_ant = chan_median(ms_str, field_i, target_dds, "DATA", ants)

    if run_setjy_upfront:
        run_setjy(ms_str, field_i, standard=standard, usescratch=True)
    model, _ = chan_median(ms_str, field_i, target_dds, "MODEL_DATA", [])

    results: dict[str, CalibrationResult] = {}
    spectra_curves: dict[str, tuple[np.ndarray, dict[int, np.ndarray]]] = {}

    for label, spec in masks.items():
        _flagdata(vis=ms_str, mode="unflag", field=str(field_i), flagbackup=False)
        pre_acc: FlagAccounting | None = None
        try:
            _apply_mask_entry(
                ms_str,
                field_i,
                target_dds,
                label,
                spec,
                native_dir=native_dir,
                allow_prefix=allow_prefix,
                refant=refant,
                gain_solint=gain_solint,
                applymode=applymode,
                combine_spw_gain=combine_spw_gain,
                tfcrop_cutoff=tfcrop_cutoff,
                outdir=outdir,
            )
            pre_acc = compute_flag_accounting(ms_str, field_i, target_dds, label=label)
            _kt, bt, _gt = run_kbg_chain(
                ms_str,
                field_i,
                refant=refant,
                gain_solint=gain_solint,
                out_dir=outdir,
                label=label,
                applymode=applymode,
                combine_spw_gain=combine_spw_gain,
            )
        except (RuntimeError, ValueError) as exc:
            if pre_acc is None:
                pre_acc = compute_flag_accounting(ms_str, field_i, target_dds, label=label)
            post_fail = FlagAccounting(
                label=label,
                parallel_hand_flagged=pre_acc.parallel_hand_total,
                parallel_hand_total=pre_acc.parallel_hand_total,
                parallel_hand_pct=100.0 if pre_acc.parallel_hand_total > 0 else 0.0,
                all_corr_flagged=pre_acc.all_corr_total,
                all_corr_total=pre_acc.all_corr_total,
                all_corr_pct=100.0 if (pre_acc.all_corr_total or 0) > 0 else 0.0,
            )
            spectra_curves[label] = (
                np.full(freq.shape, np.nan, dtype=np.float64),
                {a: np.full(freq.shape, np.nan, dtype=np.float64) for a in ants},
            )
            results[label] = CalibrationResult(
                label=label,
                ok=False,
                error=str(exc),
                pre_cal=pre_acc,
                post_cal=post_fail,
                n_valid_channels=0,
                n_total_channels=int((~edge).sum()),
                work_dir=str(outdir.resolve()),
            )
            continue

        post_acc = compute_flag_accounting(ms_str, field_i, target_dds, label=label)
        corr_med, corr_ant = chan_median(ms_str, field_i, target_dds, "CORRECTED_DATA", ants)
        spectra_curves[label] = (corr_med, corr_ant)

        rm = compute_ratio_metrics(corr_med, model, edge=edge, freq_ghz=freq)
        bp_rms = measure_bandpass_smoothness(bt)

        # Per-SPW ratio metrics
        per_spw: dict[int, dict[str, float]] = {}
        offset = 0
        for dd, w in zip(target_dds, spw_nchan.tolist()):
            sl = slice(offset, offset + w)
            sub_rm = compute_ratio_metrics(
                corr_med[sl], model[sl], edge=edge[sl], freq_ghz=freq[sl]
            )
            per_spw[int(dd)] = {
                "ratio_median": float(sub_rm["ratio_median"]),
                "ratio_mad": float(sub_rm["ratio_mad"]),
                "furthest_dev": float(sub_rm["furthest_dev"]),
                "n_valid_channels": float(sub_rm["n_valid_channels"]),
            }
            offset += w

        def _opt(val: float) -> float | None:
            return None if not np.isfinite(val) else float(val)

        results[label] = CalibrationResult(
            label=label,
            ok=True,
            error=None,
            pre_cal=pre_acc,
            post_cal=post_acc,
            ratio_median=_opt(rm["ratio_median"]),
            ratio_mad=_opt(rm["ratio_mad"]),
            ratio_p01=_opt(rm["ratio_p01"]),
            ratio_p99=_opt(rm["ratio_p99"]),
            ratio_min=_opt(rm["ratio_min"]),
            ratio_max=_opt(rm["ratio_max"]),
            furthest_dev=_opt(rm["furthest_dev"]),
            n_valid_channels=int(rm["n_valid_channels"]),
            n_total_channels=int(rm["n_total_channels"]),
            bp_smoothness_rms=bp_rms,
            work_dir=str(outdir.resolve()),
            per_spw_metrics=per_spw,
        )

    flat: dict[str, Any] = {
        "freq": freq,
        "uncorrected": raw,
        "model": model,
        "antenna_names": np.array(names),
        "dd_ids": np.array(target_dds, dtype=np.int64),
        "spw_ids": np.array([dd_spw[d] for d in target_dds], dtype=np.int64),
        "spw_nchan": spw_nchan,
    }
    for a in ants:
        flat[f"uncorrected_ant_{names[a]}"] = raw_ant[a]
    for label, (m, ma) in spectra_curves.items():
        flat[label] = m
        for a in ants:
            flat[f"{label}_ant_{names[a]}"] = ma[a]

    spectra_path = outdir / "spectra.npz"
    np.savez_compressed(spectra_path, **flat)
    for label, res_obj in results.items():
        res_obj.write_json(outdir / f"cal_{label}.json")

    return results, spectra_path


__all__ = [
    "calibrate_masks",
    "chan_median",
    "measure_bandpass_smoothness",
    "run_kbg_chain",
    "run_setjy",
]
