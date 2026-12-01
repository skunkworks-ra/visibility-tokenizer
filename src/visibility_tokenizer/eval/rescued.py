"""Rescued-band calibration survival, bandpass smoothness non-circularity check,
and rescued-only vs shared-clean vs full-band `tclean` imaging (`RescuedReport`).

Defines pixel-level rescued set `R_px = (~M_vistok) & M_B` for comparator
`B in {rflag, aoflagger}` (or any boolean mask).

NEVER imports `viz/`, `matplotlib`, `encoder/`, or `flagger/`.
Lazy-imports `casatools` / `casatasks`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import ImageStats, MaskSet, RescuedReport
from visibility_tokenizer.ms import (
    DEFAULT_SCRATCH_PREFIX,
    apply_mask_to_ms,
    baseline_query,
    check_scratch_path,
    dd_to_spw_map,
    keep_corr_indices,
    ms_chan_freq,
    ms_dd_ids,
)

from .calibrate import measure_bandpass_smoothness
from .imaging import derive_imaging_geometry, run_tclean_image
from .spectrum import bandpass_smoothness_rms


def _casatools_table() -> Any:
    from casatools import table

    return table()


def _applycal_tables(ms: str, field: int, caltables: Sequence[str | Path]) -> None:
    """Re-apply an existing `(K, B, G)` table set with `calflagstrict`."""
    from casatasks import applycal

    tabs = [str(p) for p in caltables]
    missing = [p for p in tabs if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"calibration tables not found: {missing}")
    applycal(
        vis=ms,
        field=str(int(field)),
        gaintable=tabs,
        applymode="calflagstrict",
        flagbackup=False,
    )


def compute_rescued_mask(
    vistok_mask: np.ndarray,
    comparator_mask: np.ndarray,
) -> np.ndarray:
    """Pixel-level rescued set `R_px = (~M_vistok) & M_B`."""
    mv = np.asarray(vistok_mask, dtype=bool)
    mb = np.asarray(comparator_mask, dtype=bool)
    if mv.shape != mb.shape:
        raise ValueError(
            f"vistok_mask shape {mv.shape} != comparator_mask shape {mb.shape}"
        )
    return (~mv) & mb


def find_rescued_channels(
    vistok_mask: np.ndarray,
    comparator_mask: np.ndarray,
    chan_freq_ghz: np.ndarray | None = None,
    *,
    comp_flag_thresh: float = 0.90,
    vistok_keep_thresh: float = 0.50,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Identify channel-level rescued windows where comparator flags
    `>= comp_flag_thresh` of pixels while `vistok` retains `>= vistok_keep_thresh`.

    Returns `(rescued_chan_bool, windows_ghz)`.
    """
    mv = np.asarray(vistok_mask, dtype=bool)
    mb = np.asarray(comparator_mask, dtype=bool)
    if mv.shape != mb.shape or mv.ndim != 3:
        raise ValueError(
            f"masks must be matching 3D (nrow, npol, nchan), got {mv.shape} vs {mb.shape}"
        )
    comp_frac = mb.mean(axis=(0, 1))
    vistok_keep = (~mv).mean(axis=(0, 1))
    rescued_ch = (comp_frac >= float(comp_flag_thresh)) & (
        vistok_keep >= float(vistok_keep_thresh)
    )

    windows: list[tuple[float, float]] = []
    if chan_freq_ghz is not None and rescued_ch.any():
        cf = np.asarray(chan_freq_ghz, dtype=np.float64).ravel()
        idx = np.flatnonzero(rescued_ch)
        # Split into contiguous channel runs
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for run in np.split(idx, splits):
            freqs = cf[run]
            windows.append((float(np.min(freqs)), float(np.max(freqs))))
    return rescued_ch, windows


def evaluate_rescued_pixels(
    vistok_masks: Mapping[int, np.ndarray],
    comparator_masks: Mapping[int, np.ndarray],
    *,
    post_cal_flags: Mapping[int, np.ndarray] | None = None,
    corrected_abs: Mapping[int, np.ndarray] | None = None,
    model_abs: Mapping[int, np.ndarray] | None = None,
    bp_gains_by_spw: Mapping[int, np.ndarray] | None = None,
    bp_flags_by_spw: Mapping[int, np.ndarray] | None = None,
    chan_freqs_ghz: Mapping[int, np.ndarray] | None = None,
    dd_to_spw: Mapping[int, int] | None = None,
    comp_flag_thresh: float = 0.90,
    vistok_keep_thresh: float = 0.50,
) -> dict[str, Any]:
    """Pure-NumPy rescued-pixel accounting, calibration survival,
    `|CORRECTED|/|MODEL|` strictly on `R_px`, and `B(nu)` smoothness check."""
    common_dds = sorted(set(int(k) for k in vistok_masks) & set(int(k) for k in comparator_masks))
    rescued_count = 0
    total_count = 0
    survived_count = 0
    ratios_list: list[np.ndarray] = []
    windows_ghz: list[tuple[float, float]] = []
    rescued_spw_chans: dict[int, tuple[int, ...]] = {}
    rescued_ch_by_spw: dict[int, np.ndarray] = {}
    shared_ch_by_spw: dict[int, np.ndarray] = {}

    for dd in common_dds:
        mv = np.asarray(vistok_masks[dd], dtype=bool)
        mb = np.asarray(comparator_masks[dd], dtype=bool)
        r_px = compute_rescued_mask(mv, mb)
        rescued_count += int(r_px.sum())
        total_count += int(r_px.size)

        cf = chan_freqs_ghz[dd] if chan_freqs_ghz is not None and dd in chan_freqs_ghz else None
        r_ch, wins = find_rescued_channels(
            mv,
            mb,
            cf,
            comp_flag_thresh=comp_flag_thresh,
            vistok_keep_thresh=vistok_keep_thresh,
        )
        windows_ghz.extend(wins)
        spw_id = int(dd_to_spw[dd]) if dd_to_spw is not None and dd in dd_to_spw else int(dd)
        # One channel rule for every SPW. No fallback: an SPW with no threshold
        # channel contributes no "rescued" channels (it used to mark whole clean SPWs).
        if r_ch.any():
            rescued_spw_chans[spw_id] = tuple(int(c) for c in np.flatnonzero(r_ch))
        rescued_ch_by_spw[spw_id] = r_ch
        shared_ch_by_spw[spw_id] = (~mv & ~mb).any(axis=(0, 1)) & (~r_ch)

        if post_cal_flags is not None and dd in post_cal_flags:
            pf = np.asarray(post_cal_flags[dd], dtype=bool)
            surv = r_px & (~pf)
            survived_count += int(surv.sum())
            if (
                corrected_abs is not None
                and model_abs is not None
                and dd in corrected_abs
                and dd in model_abs
                and surv.any()
            ):
                ca = np.asarray(corrected_abs[dd], dtype=np.float64)[surv]
                ma = np.asarray(model_abs[dd], dtype=np.float64)[surv]
                ok = np.isfinite(ca) & np.isfinite(ma) & (ma > 0.0)
                if ok.any():
                    ratios_list.append(ca[ok] / ma[ok])

    rescued_pct = (100.0 * rescued_count / total_count) if total_count > 0 else 0.0
    survival_pct = (
        (100.0 * survived_count / rescued_count)
        if post_cal_flags is not None and rescued_count > 0
        else None
    )

    ratio_median = ratio_mad = ratio_p99 = furthest_dev = None
    if ratios_list:
        r_all = np.concatenate(ratios_list)
        if r_all.size > 0:
            med = float(np.median(r_all))
            ratio_median = med
            ratio_mad = float(1.4826 * np.median(np.abs(r_all - med)))
            ratio_p99 = float(np.percentile(r_all, 99.0))
            furthest_dev = float(np.max(np.abs(r_all - 1.0)))

    bp_rescued_rms = bp_shared_rms = None
    if bp_gains_by_spw is not None:
        r_vals: list[float] = []
        s_vals: list[float] = []
        for spw_id, gains in bp_gains_by_spw.items():
            fl = bp_flags_by_spw.get(spw_id) if bp_flags_by_spw is not None else None
            if spw_id in rescued_ch_by_spw and rescued_ch_by_spw[spw_id].any():
                vr = bandpass_smoothness_rms(
                    gains, flagged=fl, channel_select=rescued_ch_by_spw[spw_id]
                )
                if np.isfinite(vr):
                    r_vals.append(vr)
            if spw_id in shared_ch_by_spw and shared_ch_by_spw[spw_id].any():
                vs = bandpass_smoothness_rms(
                    gains, flagged=fl, channel_select=shared_ch_by_spw[spw_id]
                )
                if np.isfinite(vs):
                    s_vals.append(vs)
        if r_vals:
            bp_rescued_rms = float(np.sqrt(np.mean(np.square(r_vals))))
        if s_vals:
            bp_shared_rms = float(np.sqrt(np.mean(np.square(s_vals))))

    return {
        "rescued_pixel_count": rescued_count,
        "total_pixel_count": total_count,
        "rescued_pixel_pct": rescued_pct,
        "rescued_survival_pct": survival_pct,
        "rescued_ratio_median": ratio_median,
        "rescued_ratio_mad": ratio_mad,
        "rescued_ratio_p99": ratio_p99,
        "rescued_furthest_dev": furthest_dev,
        "bp_smoothness_rescued_rms": bp_rescued_rms,
        "bp_smoothness_shared_rms": bp_shared_rms,
        "rescued_windows_ghz": tuple(sorted(windows_ghz)),
        "rescued_spw_chans": rescued_spw_chans,
        "rescued_ch_by_spw": rescued_ch_by_spw,
        "shared_ch_by_spw": shared_ch_by_spw,
    }


def _load_mask_dict(
    src: MaskSet | Mapping[int, np.ndarray] | str | Path,
    dd_ids: Sequence[int],
    label_hint: str,
) -> dict[int, np.ndarray]:
    if isinstance(src, MaskSet):
        return {int(dd): np.load(p).astype(bool, copy=False) for dd, p in src.spw_files.items() if int(dd) in dd_ids}
    if isinstance(src, Mapping):
        return {int(dd): np.asarray(src[dd], dtype=bool) for dd in dd_ids if int(dd) in src}
    d = Path(src)
    out: dict[int, np.ndarray] = {}
    for dd in dd_ids:
        for pat in (f"spw{dd}_{label_hint}.npy", f"spw{dd}_clusters.npy"):
            p = d / pat
            if p.exists():
                out[int(dd)] = np.load(p).astype(bool, copy=False)
                break
    return out


def evaluate_rescued_band(
    ms: str | Path,
    field: int,
    vistok_masks: MaskSet | Mapping[int, np.ndarray] | str | Path,
    comparator_masks: MaskSet | Mapping[int, np.ndarray] | str | Path,
    *,
    comparator_label: str,
    dataset: str = "",
    field_name: str = "",
    dd_ids: Sequence[int] | None = None,
    bp_table: str | Path | None = None,
    out_dir: str | Path | None = None,
    run_imaging: bool = True,
    target_type: str = "calibrator",
    niter: int | None = None,
    nsigma: float = 3.0,
    weighting: str = "briggs",
    robust: float = 0.5,
    imsize: int | None = None,
    cell_arcsec: float | None = None,
    comp_flag_thresh: float = 0.90,
    vistok_keep_thresh: float = 0.50,
    vistok_caltables: Sequence[str | Path] | None = None,
    comparator_caltables: Sequence[str | Path] | None = None,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
) -> RescuedReport:
    """End-to-end rescued-band evaluation on a `vistok`-calibrated scratch MS.

    Assumes `ms` currently holds `CORRECTED_DATA`, `MODEL_DATA`, and post-cal
    `FLAG` from the `vistok`-flagged calibration.
    Measures:
      1. Pixel-level rescued set `R_px = (~M_vistok) & M_B`.
      2. Calibration survival and `|CORRECTED|/|MODEL|` strictly on `R_px`.
      3. Bandpass `B(nu)` smoothness residual across rescued vs shared channels.
      4. When `run_imaging=True` and `out_dir` is provided: `tclean` imaging of
         (a) shared-clean `(~M_vistok) & (~M_B)`,
         (b) rescued-only `R_px`,
         (c) full `vistok` `~M_vistok`, and
         (d) full comparator `~M_B`, calibrated with the comparator's OWN
             `(K, B, G)` tables and post-cal flags (`comparator_caltables`),
         reporting `rms_reduction_pct` and `dr_gain_ratio`.

    (a) to (c) use the vistok calibration already in the MS. (d) needs both
    `comparator_caltables` (to re-apply the comparator calibration) and
    `vistok_caltables` (to restore the vistok state afterwards); without them
    (d) is reported as not ok rather than imaged from vistok-calibrated data.
    """
    ms_str = check_scratch_path(ms, allow_prefix)
    field_i = int(field)
    target_dds = ms_dd_ids(ms_str, field=field_i) if dd_ids is None else [int(d) for d in dd_ids]
    dd_spw = dd_to_spw_map(ms_str, target_dds)

    mv_map = _load_mask_dict(vistok_masks, target_dds, "vistok")
    mb_map = _load_mask_dict(comparator_masks, target_dds, comparator_label)
    common_dds = sorted(set(mv_map) & set(mb_map))

    chan_freqs_ghz = {dd: ms_chan_freq(ms_str, dd) / 1e9 for dd in common_dds}
    post_cal_flags: dict[int, np.ndarray] = {}
    corrected_abs: dict[int, np.ndarray] = {}
    model_abs: dict[int, np.ndarray] = {}
    model_flux_vals: list[float] = []

    t = _casatools_table()
    t.open(ms_str)
    try:
        has_corr = "CORRECTED_DATA" in t.colnames()
        has_mod = "MODEL_DATA" in t.colnames()
        for dd in common_dds:
            sub = t.query(baseline_query(dd, field=field_i))
            try:
                if sub.nrows() == 0:
                    continue
                fl = np.asarray(sub.getcol("FLAG"), dtype=bool)
                keep = keep_corr_indices(fl.shape[0])
                pf = np.transpose(fl[keep], (2, 0, 1))
                if "FLAG_ROW" in sub.colnames():
                    fr = np.asarray(sub.getcol("FLAG_ROW"), dtype=bool)
                    pf = pf | fr[:, None, None]
                post_cal_flags[dd] = pf

                if has_corr:
                    cd = sub.getcol("CORRECTED_DATA")[keep]
                    corrected_abs[dd] = np.abs(np.transpose(cd, (2, 0, 1))).astype(np.float32)
                if has_mod:
                    md = sub.getcol("MODEL_DATA")[keep]
                    ma = np.abs(np.transpose(md, (2, 0, 1))).astype(np.float32)
                    model_abs[dd] = ma
                    unfl = ma[~pf]
                    if unfl.size > 0:
                        model_flux_vals.append(float(np.median(unfl)))
            finally:
                sub.close()
    finally:
        t.close()

    px_eval = evaluate_rescued_pixels(
        mv_map,
        mb_map,
        post_cal_flags=post_cal_flags,
        corrected_abs=corrected_abs if corrected_abs else None,
        model_abs=model_abs if model_abs else None,
        chan_freqs_ghz=chan_freqs_ghz,
        dd_to_spw=dd_spw,
        comp_flag_thresh=comp_flag_thresh,
        vistok_keep_thresh=vistok_keep_thresh,
    )

    bp_rescued_rms = px_eval["bp_smoothness_rescued_rms"]
    bp_shared_rms = px_eval["bp_smoothness_shared_rms"]
    if bp_table is not None and Path(bp_table).exists():
        bp_rescued_rms = measure_bandpass_smoothness(
            bp_table, channel_select_by_spw=px_eval["rescued_ch_by_spw"]
        )
        bp_shared_rms = measure_bandpass_smoothness(
            bp_table, channel_select_by_spw=px_eval["shared_ch_by_spw"]
        )

    shared_img: ImageStats | None = None
    rescued_img: ImageStats | None = None
    vistok_img: ImageStats | None = None
    comp_img: ImageStats | None = None
    rms_red_pct: float | None = None
    dr_gain: float | None = None

    if run_imaging and out_dir is not None and common_dds:
        outdir = Path(out_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        model_flux = float(np.median(model_flux_vals)) if model_flux_vals else None

        # Full-band geometry for shared cell/imsize reference
        full_geom = derive_imaging_geometry(
            ms_str, field_i, dd_ids=common_dds, target_type=target_type
        )
        ref_bw = float(full_geom["bandwidth_ghz"])
        shared_cell = float(cell_arcsec) if cell_arcsec is not None else float(full_geom["cell_arcsec"])
        shared_imsize = int(imsize) if imsize is not None else int(full_geom["imsize"])

        # Snapshot current post-cal FLAG so we can restore after subset imaging
        saved_flags: dict[int, np.ndarray] = {dd: post_cal_flags[dd].copy() for dd in common_dds}

        # (label, flag masks, channel selection, use comparator's own calibration)
        subsets: list[tuple[str, dict[int, np.ndarray], dict[int, np.ndarray], bool]] = []
        # 1. Shared-clean: keep (~mv & ~mb) -> flag (mv | mb | pf)
        m_shared = {dd: mv_map[dd] | mb_map[dd] | saved_flags[dd] for dd in common_dds}
        ch_shared = {dd: (~m_shared[dd]).any(axis=(0, 1)) for dd in common_dds}
        subsets.append(("shared_clean", m_shared, ch_shared, False))

        # 2. Rescued-only: keep (~mv & mb & ~pf) -> flag ~( (~mv) & mb & (~pf) )
        m_rescued = {dd: ~((~mv_map[dd]) & mb_map[dd] & (~saved_flags[dd])) for dd in common_dds}
        ch_rescued = {dd: (~m_rescued[dd]).any(axis=(0, 1)) for dd in common_dds}
        subsets.append(("rescued_only", m_rescued, ch_rescued, False))

        # 3. Full vistok: flag (mv | pf)
        m_vistok_full = {dd: mv_map[dd] | saved_flags[dd] for dd in common_dds}
        ch_vistok = {dd: (~m_vistok_full[dd]).any(axis=(0, 1)) for dd in common_dds}
        subsets.append(("vistok_full", m_vistok_full, ch_vistok, False))

        # 4. Full comparator: its own pre-cal mask only. `saved_flags` holds the
        # vistok post-cal FLAG (which contains M_vistok), so OR-ing it in made this
        # image identical to shared-clean. calflagstrict adds the comparator's own
        # post-cal flags when its tables are re-applied below. Done last.
        m_comp_full = {dd: mb_map[dd].copy() for dd in common_dds}
        ch_comp = {dd: (~m_comp_full[dd]).any(axis=(0, 1)) for dd in common_dds}
        subsets.append((f"{comparator_label}_full", m_comp_full, ch_comp, True))

        img_results: dict[str, ImageStats] = {}
        npz_maps: dict[str, np.ndarray] = {}
        comp_cal_applied = False
        try:
            for sub_label, sub_masks, sub_ch, use_comp_cal in subsets:
                if not any(ch.any() for ch in sub_ch.values()):
                    img_results[sub_label] = ImageStats(
                        label=sub_label, ok=False, error="all pixels flagged in subset"
                    )
                    continue
                if use_comp_cal and (comparator_caltables is None or vistok_caltables is None):
                    img_results[sub_label] = ImageStats(
                        label=sub_label,
                        ok=False,
                        error=(
                            "comparator image needs comparator_caltables and "
                            "vistok_caltables; not imaged from vistok-calibrated data"
                        ),
                    )
                    continue
                apply_mask_to_ms(
                    ms_str,
                    sub_masks,
                    dd_ids=common_dds,
                    field=field_i,
                    clear_first=True,
                    allow_prefix=allow_prefix,
                )
                if use_comp_cal:
                    _applycal_tables(ms_str, field_i, comparator_caltables)
                    comp_cal_applied = True
                st, pair = run_tclean_image(
                    ms_str,
                    field_i,
                    outdir / f"img_{sub_label}",
                    dd_ids=common_dds,
                    label=sub_label,
                    target_type=target_type,
                    weighting=weighting,
                    robust=robust,
                    niter=niter,
                    nsigma=nsigma,
                    imsize=shared_imsize,
                    cell_arcsec=shared_cell,
                    chan_mask_by_dd=sub_ch,
                    model_flux_jy=model_flux,
                    ref_bandwidth_ghz=ref_bw,
                    allow_prefix=allow_prefix,
                )
                img_results[sub_label] = st
                if pair is not None:
                    npz_maps[f"{sub_label}_image"] = pair[0].astype(np.float32)
                    npz_maps[f"{sub_label}_residual"] = pair[1].astype(np.float32)
        finally:
            # Restore original post-cal flags
            apply_mask_to_ms(
                ms_str,
                saved_flags,
                dd_ids=common_dds,
                field=field_i,
                clear_first=True,
                allow_prefix=allow_prefix,
            )
            # Restore vistok CORRECTED_DATA if the comparator calibration overwrote it.
            if comp_cal_applied and vistok_caltables is not None:
                _applycal_tables(ms_str, field_i, vistok_caltables)

        if npz_maps:
            np.savez_compressed(outdir / f"rescued_images_{comparator_label}.npz", **npz_maps)

        shared_img = img_results.get("shared_clean")
        rescued_img = img_results.get("rescued_only")
        vistok_img = img_results.get("vistok_full")
        comp_img = img_results.get(f"{comparator_label}_full")

        if (
            vistok_img is not None
            and comp_img is not None
            and vistok_img.ok
            and comp_img.ok
        ):
            if (
                vistok_img.off_source_rms_jy_beam is not None
                and comp_img.off_source_rms_jy_beam is not None
                and comp_img.off_source_rms_jy_beam > 0.0
            ):
                rms_red_pct = 100.0 * (
                    1.0 - vistok_img.off_source_rms_jy_beam / comp_img.off_source_rms_jy_beam
                )
            if (
                vistok_img.dynamic_range is not None
                and comp_img.dynamic_range is not None
                and comp_img.dynamic_range > 0.0
            ):
                dr_gain = vistok_img.dynamic_range / comp_img.dynamic_range

    report = RescuedReport(
        dataset=dataset or Path(ms_str).name,
        field_name=field_name or f"field{field_i}",
        comparator=comparator_label,
        rescued_pixel_count=int(px_eval["rescued_pixel_count"]),
        total_pixel_count=int(px_eval["total_pixel_count"]),
        rescued_pixel_pct=float(px_eval["rescued_pixel_pct"]),
        rescued_survival_pct=px_eval["rescued_survival_pct"],
        rescued_ratio_median=px_eval["rescued_ratio_median"],
        rescued_ratio_mad=px_eval["rescued_ratio_mad"],
        rescued_ratio_p99=px_eval["rescued_ratio_p99"],
        rescued_furthest_dev=px_eval["rescued_furthest_dev"],
        bp_smoothness_rescued_rms=bp_rescued_rms,
        bp_smoothness_shared_rms=bp_shared_rms,
        rescued_windows_ghz=px_eval["rescued_windows_ghz"],
        rescued_spw_chans=px_eval["rescued_spw_chans"],
        shared_clean_image=shared_img,
        rescued_only_image=rescued_img,
        vistok_full_image=vistok_img,
        comparator_full_image=comp_img,
        rms_reduction_pct=rms_red_pct,
        dr_gain_ratio=dr_gain,
        provenance={
            "ms": ms_str,
            "field": field_i,
            "dd_ids": common_dds,
            "bp_table": None if bp_table is None else str(bp_table),
            "run_imaging": bool(run_imaging),
        },
    )
    if out_dir is not None:
        report.write_json(Path(out_dir) / f"rescued_report_{comparator_label}.json")
    return report


__all__ = [
    "compute_rescued_mask",
    "evaluate_rescued_band",
    "evaluate_rescued_pixels",
    "find_rescued_channels",
]
