"""Clean CASA `tclean` continuum & subset-band imaging wrapper.

Fixes all `scripts/stage3_image.py` defects:
1. Uses `dd_to_spw_map` (never raw `DATA_DESC_ID`) to index `SPECTRAL_WINDOW`.
2. Recomputes `frac_bw` on the selected subset (`dd_ids` + optional
   `chan_mask_by_dd`), selecting `deconvolver="hogbom", nterms=1` whenever
   `frac_bw <= mtmfs_frac_bw` (narrowband / rescued-band subsets).
3. Computes `cell_arcsec` from `f_max` (`lambda_min = c / f_max`), not `f_center`.
4. Cleans with `nsigma=3.0` + `niter` cap and `savemodel="none"`.
5. Reports `peak_jy_beam`, off-source annulus `off_source_rms_jy_beam`,
   `dynamic_range`, `flux_ratio`, and bandwidth-normalized thermal RMS
   `norm_thermal_rms_jy_beam` in an `ImageStats` contract.

NEVER imports `viz/`, `matplotlib`, `encoder/`, or `flagger/`.
Lazy-imports `casatools` / `casatasks`.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import ImageStats
from visibility_tokenizer.ms import (
    DEFAULT_SCRATCH_PREFIX,
    baseline_query,
    check_scratch_path,
    dd_to_spw_map,
    ms_dd_ids,
)

C_MPS: float = 299_792_458.0
RAD_TO_ARCSEC: float = 180.0 * 3600.0 / math.pi


def _casatools_table() -> Any:
    from casatools import table

    return table()


def next_composite(n: int) -> int:
    """Smallest even 5-smooth integer (`2^a * 3^b * 5^c`, `a >= 1`) `>= n`."""
    n = max(int(math.ceil(n)), 2)
    best: int | None = None
    max_exp2 = int(math.ceil(math.log2(n))) + 2
    for a in range(1, max_exp2 + 1):
        p2 = 2**a
        b = 0
        while True:
            p23 = p2 * (3**b)
            if best is not None and p23 >= best:
                break
            c = 0
            while True:
                val = p23 * (5**c)
                if val >= n:
                    if best is None or val < best:
                        best = val
                    break
                c += 1
            if p23 >= n:
                break
            b += 1
    assert best is not None
    return best


def round_sig(x: float, sig: int = 2) -> float:
    if x <= 0 or not math.isfinite(x):
        return x
    exp = math.floor(math.log10(x))
    return round(x, sig - 1 - exp)


def derive_imaging_geometry(
    ms: str | Path,
    field: int,
    dd_ids: Sequence[int] | None = None,
    *,
    target_type: str = "calibrator",
    mtmfs_frac_bw: float = 0.20,
    imsize_override: int | None = None,
    cell_override: float | None = None,
    chan_mask_by_dd: Mapping[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Derive `tclean` geometry strictly on the selected `(dd_ids, chan_mask_by_dd)`
    subset, mapping `DATA_DESC_ID -> SPECTRAL_WINDOW_ID` via `dd_to_spw_map` and
    computing `cell_arcsec` from `f_max`."""
    ms_str = str(ms)
    field_i = int(field)
    target_dds = ms_dd_ids(ms_str, field=field_i) if dd_ids is None else [int(d) for d in dd_ids]
    if not target_dds:
        raise ValueError(f"No DATA_DESC_IDs available for {ms_str} field {field_i}")

    dd_spw = dd_to_spw_map(ms_str, target_dds)

    tsw = _casatools_table()
    tsw.open(f"{ms_str}/SPECTRAL_WINDOW")
    f_los: list[float] = []
    f_his: list[float] = []
    selected_freqs: list[np.ndarray] = []
    selected_bw_hz = 0.0
    try:
        has_cw = "CHAN_WIDTH" in tsw.colnames()
        for dd in target_dds:
            spw_id = dd_spw[dd]
            cf = np.asarray(tsw.getcell("CHAN_FREQ", spw_id), dtype=np.float64).ravel()
            if has_cw:
                cw = np.abs(np.asarray(tsw.getcell("CHAN_WIDTH", spw_id), dtype=np.float64).ravel())
            elif cf.size > 1:
                cw = np.full(cf.shape, float(np.median(np.abs(np.diff(cf)))), dtype=np.float64)
            else:
                cw = np.array([1.0], dtype=np.float64)

            if chan_mask_by_dd is not None:
                if dd not in chan_mask_by_dd:
                    continue
                sel = np.asarray(chan_mask_by_dd[dd], dtype=bool).ravel()
                if sel.shape != cf.shape:
                    raise ValueError(
                        f"dd {dd}: chan_mask shape {sel.shape} != nchan {cf.shape}"
                    )
                if not sel.any():
                    continue
                cf = cf[sel]
                cw = cw[sel]

            f_los.append(float(np.min(cf - 0.5 * cw)))
            f_his.append(float(np.max(cf + 0.5 * cw)))
            selected_freqs.append(cf)
            selected_bw_hz += float(np.sum(cw))
    finally:
        tsw.close()

    if not f_los:
        raise ValueError("Selected channel subset is empty; cannot derive imaging geometry")

    f_min_hz = min(f_los)
    f_max_hz = max(f_his)
    all_cf = np.concatenate(selected_freqs)
    eff_freq_hz = float(np.mean(all_cf))
    span_bw_hz = max(f_max_hz - f_min_hz, 1.0)
    bandwidth_hz = max(selected_bw_hz, 1.0)
    frac_bw = span_bw_hz / eff_freq_hz

    # Cell size MUST be computed from f_max (shortest wavelength -> finest resolution)
    lambda_min_m = C_MPS / f_max_hz
    lambda_eff_m = C_MPS / eff_freq_hz

    ta = _casatools_table()
    ta.open(f"{ms_str}/ANTENNA")
    try:
        dish_m = (
            float(np.median(ta.getcol("DISH_DIAMETER")))
            if "DISH_DIAMETER" in ta.colnames() and ta.nrows() > 0
            else 25.0
        )
    finally:
        ta.close()

    t = _casatools_table()
    t.open(ms_str)
    max_uv_m = 0.0
    try:
        for dd in target_dds:
            sub = t.query(baseline_query(dd, field=field_i))
            try:
                if sub.nrows() > 0 and "UVW" in sub.colnames():
                    uvw = np.asarray(sub.getcol("UVW"), dtype=np.float64)
                    uv = np.hypot(uvw[0], uvw[1])
                    if np.isfinite(uv).any():
                        max_uv_m = max(max_uv_m, float(np.nanmax(uv)))
            finally:
                sub.close()
    finally:
        t.close()

    if max_uv_m <= 0.0:
        raise ValueError(f"No valid baselines found in {ms_str} field {field_i}")

    expected_beam_arcsec = (lambda_min_m / max_uv_m) * RAD_TO_ARCSEC
    cell_arcsec = (
        float(cell_override)
        if cell_override is not None
        else round_sig(expected_beam_arcsec / 4.0, 2)
    )
    pb_fwhm_arcsec = (1.02 * lambda_eff_m / dish_m) * RAD_TO_ARCSEC

    if imsize_override is not None:
        imsize = next_composite(int(imsize_override))
    elif target_type == "calibrator":
        imsize = 256
    else:
        imsize = next_composite(int(math.ceil(3.0 * pb_fwhm_arcsec / cell_arcsec)))

    fresnel = (dish_m**2) / (max_uv_m * lambda_eff_m)
    if target_type == "target" and fresnel < 0.9:
        gridder = "wproject"
        wprojplanes = (
            16
            if fresnel >= 0.7
            else (32 if fresnel >= 0.4 else (64 if fresnel >= 0.1 else 128))
        )
    else:
        gridder = "standard"
        wprojplanes = 1

    use_mtmfs = frac_bw > float(mtmfs_frac_bw)
    deconvolver = "mtmfs" if use_mtmfs else "hogbom"
    nterms = 2 if use_mtmfs else 1

    return {
        "dd_ids": target_dds,
        "spw_ids": [dd_spw[d] for d in target_dds],
        "f_min_ghz": f_min_hz / 1e9,
        "f_max_ghz": f_max_hz / 1e9,
        "eff_freq_ghz": eff_freq_hz / 1e9,
        "span_bandwidth_ghz": span_bw_hz / 1e9,
        "bandwidth_ghz": bandwidth_hz / 1e9,
        "frac_bw": frac_bw,
        "dish_diameter_m": dish_m,
        "max_uv_m": max_uv_m,
        "expected_beam_arcsec": expected_beam_arcsec,
        "pb_fwhm_arcsec": pb_fwhm_arcsec,
        "cell_arcsec": cell_arcsec,
        "imsize": imsize,
        "specmode": "mfs",
        "deconvolver": deconvolver,
        "nterms": nterms,
        "gridder": gridder,
        "wprojplanes": wprojplanes,
    }


def _to_arcsec(q: Mapping[str, Any]) -> float:
    val = float(q["value"])
    unit = str(q.get("unit", "arcsec")).lower()
    if unit in ("arcsec", "''", '"'):
        return val
    if unit in ("arcmin", "'"):
        return val * 60.0
    if unit in ("deg", "degree", "degrees"):
        return val * 3600.0
    if unit in ("rad", "radian", "radians"):
        return val * RAD_TO_ARCSEC
    return val


def read_casa_image(path: str | Path) -> tuple[np.ndarray, dict[str, float]]:
    """Read a 2D `(Dec, RA)` CASA image array and its restoring beam dict."""
    from casatools import image as ia_tool

    ia = ia_tool()
    ia.open(str(path))
    try:
        arr = np.asarray(ia.getchunk(), dtype=np.float64)
        mask = np.asarray(ia.getchunk(getmask=True), dtype=bool)
        rb = ia.restoringbeam()
    finally:
        ia.close()

    arr = np.where(mask, arr, np.nan)
    while arr.ndim > 2:
        arr = arr[..., 0]
    img2d = arr.T.copy()

    beam: dict[str, float] = {}
    if isinstance(rb, dict):
        if "beams" in rb:
            first_chan = next(iter(rb["beams"].values()))
            rb = next(iter(first_chan.values()))
        if "major" in rb and "minor" in rb:
            beam = {
                "major_arcsec": _to_arcsec(rb["major"]),
                "minor_arcsec": _to_arcsec(rb["minor"]),
                "pa_deg": float(rb.get("positionangle", {}).get("value", 0.0)),
            }
    return img2d, beam


def clean_tclean_products(prefix: Path) -> None:
    for p in prefix.parent.glob(f"{prefix.name}.*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


def measure_image_stats(
    img: np.ndarray,
    res: np.ndarray,
    beam: Mapping[str, float],
    cell_arcsec: float,
    *,
    label: str = "image",
    image_path: str | None = None,
    geom: Mapping[str, Any] | None = None,
    model_flux_jy: float | None = None,
    ref_bandwidth_ghz: float | None = None,
) -> ImageStats:
    """Compute `ImageStats` (peak, off-source annulus MAD RMS, dynamic range,
    model flux ratio, and bandwidth-normalized thermal RMS)."""
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.ogrid[:ny, :nx]
    rr = np.hypot(xx - cx, yy - cy)
    bmaj = float(beam.get("major_arcsec", 4.0 * cell_arcsec))
    bmin = float(beam.get("minor_arcsec", bmaj))
    bmaj_px = bmaj / max(float(cell_arcsec), 1e-9)
    excl_r = max(5.0 * bmaj_px, 0.15 * min(nx, ny))
    annulus = (rr >= excl_r) & np.isfinite(img)

    finite_img = np.isfinite(img)
    peak_jy = float(np.nanmax(img)) if finite_img.any() else float("nan")
    if annulus.any():
        vals = img[annulus]
        med = float(np.median(vals))
        off_rms = float(1.4826 * np.median(np.abs(vals - med)))
    elif np.isfinite(res).any():
        off_rms = float(np.sqrt(np.nanmean(res**2)))
    else:
        off_rms = float("nan")

    dr = (
        peak_jy / off_rms
        if math.isfinite(peak_jy) and math.isfinite(off_rms) and off_rms > 0.0
        else float("nan")
    )
    flux_ratio = (
        peak_jy / float(model_flux_jy)
        if model_flux_jy is not None
        and model_flux_jy > 0.0
        and math.isfinite(peak_jy)
        else None
    )

    bw_ghz = float(geom["bandwidth_ghz"]) if geom and "bandwidth_ghz" in geom else None
    ref_bw = float(ref_bandwidth_ghz) if ref_bandwidth_ghz is not None else 1.0
    norm_rms = (
        off_rms * math.sqrt(bw_ghz / ref_bw)
        if bw_ghz is not None and bw_ghz > 0.0 and ref_bw > 0.0 and math.isfinite(off_rms)
        else None
    )

    return ImageStats(
        label=label,
        ok=True,
        error=None,
        image_path=image_path,
        peak_jy_beam=peak_jy if math.isfinite(peak_jy) else None,
        off_source_rms_jy_beam=off_rms if math.isfinite(off_rms) else None,
        dynamic_range=dr if math.isfinite(dr) else None,
        model_flux_jy=model_flux_jy,
        flux_ratio=flux_ratio,
        eff_freq_ghz=float(geom["eff_freq_ghz"]) if geom and "eff_freq_ghz" in geom else None,
        bandwidth_ghz=bw_ghz,
        frac_bw=float(geom["frac_bw"]) if geom and "frac_bw" in geom else None,
        norm_thermal_rms_jy_beam=norm_rms,
        deconvolver=str(geom["deconvolver"]) if geom and "deconvolver" in geom else None,
        nterms=int(geom["nterms"]) if geom and "nterms" in geom else 1,
        cell_arcsec=float(cell_arcsec),
        imsize=int(ny),
        beam_major_arcsec=bmaj,
        beam_minor_arcsec=bmin,
    )


def run_tclean_image(
    ms: str | Path,
    field: int,
    out_prefix: str | Path,
    *,
    dd_ids: Sequence[int] | None = None,
    spw_selection: str = "",
    label: str = "image",
    target_type: str = "calibrator",
    weighting: str = "briggs",
    robust: float = 0.5,
    niter: int | None = None,
    nsigma: float = 3.0,
    mtmfs_frac_bw: float = 0.20,
    imsize: int | None = None,
    cell_arcsec: float | None = None,
    chan_mask_by_dd: Mapping[int, np.ndarray] | None = None,
    geom: Mapping[str, Any] | None = None,
    model_flux_jy: float | None = None,
    ref_bandwidth_ghz: float | None = None,
    keep_products: bool = False,
    pblimit: float = 0.2,
    outliers: Sequence[Mapping[str, Any]] | None = None,
    gridder: str | None = None,
    wprojplanes: int | None = None,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
) -> tuple[ImageStats, tuple[np.ndarray, np.ndarray] | None]:
    """Run CASA `tclean` with `nsigma=3.0` + `niter` cap and `savemodel='none'`.

    Returns `(ImageStats, (img2d, res2d) | None)`. Catches `RuntimeError` and
    `ValueError` cleanly so one failed image never aborts a comparison.
    """
    from casatasks import tclean

    ms_str = check_scratch_path(ms, allow_prefix)
    field_i = int(field)
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    niter_eff = int(niter) if niter is not None else (500 if target_type == "calibrator" else 5000)

    try:
        g = (
            dict(geom)
            if geom is not None
            else derive_imaging_geometry(
                ms_str,
                field_i,
                dd_ids=dd_ids,
                target_type=target_type,
                mtmfs_frac_bw=mtmfs_frac_bw,
                imsize_override=imsize,
                cell_override=cell_arcsec,
                chan_mask_by_dd=chan_mask_by_dd,
            )
        )
    except (RuntimeError, ValueError) as exc:
        return ImageStats(label=label, ok=False, error=str(exc)), None
    if gridder is not None:  # override the Fresnel-number choice
        g["gridder"] = gridder
    if wprojplanes is not None:  # -1: CASA picks the number of w-planes
        g["wprojplanes"] = int(wprojplanes)

    # Outlier fields (e.g. a bright source in a far sidelobe): one dict each with
    # name, phasecenter (CASA string), imsize (px); cell defaults to the main field's.
    out_prefixes = [Path(f"{prefix}_{o['name']}") for o in (outliers or [])]
    outlierfile = ""
    if outliers:
        lines = []
        for o, op in zip(outliers, out_prefixes):
            clean_tclean_products(op)
            n = int(o["imsize"])
            lines += [
                f"imagename={op}",
                f"imsize=[{n},{n}]",
                f"cell=[{o.get('cell_arcsec', g['cell_arcsec'])}arcsec]",
                f"phasecenter={o['phasecenter']}",
                "",
            ]
        outlierfile = str(prefix.parent / f"{prefix.name}_outliers.txt")
        Path(outlierfile).write_text("\n".join(lines))
    clean_tclean_products(prefix)
    suffix = ".tt0" if int(g["nterms"]) > 1 else ""
    try:
        tclean(
            vis=ms_str,
            imagename=str(prefix),
            field=str(field_i),
            spw=str(spw_selection),
            datacolumn="corrected",
            stokes="I",
            specmode=str(g["specmode"]),
            deconvolver=str(g["deconvolver"]),
            nterms=int(g["nterms"]),
            gridder=str(g["gridder"]),
            wprojplanes=int(g["wprojplanes"]),
            imsize=[int(g["imsize"]), int(g["imsize"])],
            cell=[f"{g['cell_arcsec']}arcsec"],
            weighting=weighting,
            robust=float(robust),
            niter=niter_eff,
            nsigma=float(nsigma),
            savemodel="none",
            pblimit=float(pblimit),  # < 0: no primary-beam mask on the image
            outlierfile=outlierfile,
            interactive=False,
            verbose=False,
        )
        img_path = Path(f"{prefix}.image{suffix}")
        res_path = Path(f"{prefix}.residual{suffix}")
        if not (img_path.exists() and res_path.exists()):
            raise RuntimeError(f"Expected {img_path.name} not produced by tclean")
        img2d, beam = read_casa_image(img_path)
        res2d, _ = read_casa_image(res_path)
        stats = measure_image_stats(
            img2d,
            res2d,
            beam,
            float(g["cell_arcsec"]),
            label=label,
            image_path=str(img_path.resolve()) if keep_products else None,
            geom=g,
            model_flux_jy=model_flux_jy,
            ref_bandwidth_ghz=ref_bandwidth_ghz,
        )
        return stats, (img2d, res2d)
    except (RuntimeError, ValueError) as exc:
        return (
            ImageStats(
                label=label,
                ok=False,
                error=str(exc),
                eff_freq_ghz=float(g["eff_freq_ghz"]),
                bandwidth_ghz=float(g["bandwidth_ghz"]),
                frac_bw=float(g["frac_bw"]),
                deconvolver=str(g["deconvolver"]),
                nterms=int(g["nterms"]),
                cell_arcsec=float(g["cell_arcsec"]),
                imsize=int(g["imsize"]),
            ),
            None,
        )
    finally:
        if not keep_products:
            clean_tclean_products(prefix)
            for op in out_prefixes:
                clean_tclean_products(op)


__all__ = [
    "C_MPS",
    "RAD_TO_ARCSEC",
    "clean_tclean_products",
    "derive_imaging_geometry",
    "measure_image_stats",
    "next_composite",
    "read_casa_image",
    "round_sig",
    "run_tclean_image",
]
