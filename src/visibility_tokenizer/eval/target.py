"""Image a science target after rflag and after vistok, calibrated from its calibrators.

Inputs: three single-field MSs (flux/bandpass calibrator, phase calibrator, target),
each with a finished ``vistok flag`` or ``vistok benchmark`` run directory holding
its vistok masks. They are joined once into ``concat`` (fields 0, 1, 2).

Per flagger (rflag first, then vistok), from an unflagged concat (0/1/2 below = flux/phase/target
roles; their field ids in the concat are looked up by name):
  flags   vistok: cached masks of each field
          rflag : tfcrop (DATA) on 0,1,2 -> preliminary K/B/G -> rflag on RESIDUAL
                  for 0,1 and on CORRECTED for 2 (no model on the target)
  cal     setjy 0 (Perley-Butler 2017); K, B on 0; G (ap, per integration) on 0,1;
          fluxscale 0 -> 1; applycal to 2 (K, B from 0; G from 1), calflagstrict
  image   tclean of field 2
Then, on the vistok calibration, three more images of field 2:
  shared_clean     pixels neither pass flagged
  vistok_only      pixels the rflag pass flagged and vistok kept
  rescued_channels channels rflag flags >= chan_flag_thresh and vistok keeps >=
                   vistok_keep_thresh (find_rescued_channels), vistok flags inside

Outputs in ``out_dir``: target_image_report.json, target_images.npz, caltables,
img_* CASA images, plots/target_compare_rflag.png.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

PANELS = (  # same 2 x 4 layout as the calibrator rescued-band figure
    ("shared_clean", "Shared-clean band"),
    ("vistok_only", "Rescued-only band"),
    ("vistok", "vistok full band"),
    ("rflag", "tfcrop + rflag full band"),
)


def _field_work_dir(run_dir: Path) -> Path:
    works = sorted((Path(run_dir) / "_work").glob("field*"))
    if len(works) != 1:
        raise RuntimeError(f"{run_dir}: expected one field work dir under _work/, found {works}")
    return works[0]


def _calibrate(concat: str, label: str, outdir: Path, refant: str, fx: str, ph: str, tg: str) -> None:
    """K, B on flux cal; G on flux+phase cal; fluxscale flux -> phase; apply to all three."""
    from casatasks import applycal, bandpass, fluxscale, gaincal

    kt, bt, gt, ft = (str(outdir / f"{n}_{label}") for n in ("delay.K", "bandpass.B", "gain.G", "flux.G"))
    for p in (kt, bt, gt, ft):
        shutil.rmtree(p, ignore_errors=True)
    gaincal(vis=concat, caltable=kt, field=fx, gaintype="K", solint="inf", combine="scan", refant=refant, minsnr=3.0)
    bandpass(vis=concat, caltable=bt, field=fx, solint="inf", combine="scan", refant=refant,
             solnorm=False, minsnr=3.0, gaintable=[kt])
    gaincal(vis=concat, caltable=gt, field=f"{fx},{ph}", gaintype="G", calmode="ap", solint="int",
            refant=refant, minsnr=3.0, gaintable=[kt, bt])
    fluxscale(vis=concat, caltable=gt, fluxtable=ft, reference=fx, transfer=ph)
    for f, gf in ((fx, fx), (ph, ph), (tg, ph)):
        applycal(vis=concat, field=f, gaintable=[kt, bt, ft], gainfield=[fx, fx, gf],
                 interp=["", "", "linear"], applymode="calflagstrict", flagbackup=False)


def _flag_pct(fl: dict[int, np.ndarray]) -> float:
    n = sum(int(a.sum()) for a in fl.values())
    tot = sum(int(a.size) for a in fl.values())
    return 100.0 * n / max(tot, 1)


def run_target_image(
    flux_cal_ms: str | Path,
    flux_cal_run: str | Path,
    phase_cal_ms: str | Path,
    phase_cal_run: str | Path,
    target_ms: str | Path,
    target_run: str | Path,
    out_dir: str | Path,
    *,
    concat: str | Path,
    refant: str,
    tfcrop_cutoff: float = 4.0,
    chan_flag_thresh: float = 0.90,
    vistok_keep_thresh: float = 0.50,
    allow_prefix: str | Path | None = None,
    plot_fn: Callable[[Path, dict, dict], Path] | None = None,
) -> dict[str, Any]:
    from casatasks import concat as casa_concat
    from casatasks import flagdata

    from visibility_tokenizer.eval.calibrate import run_setjy
    from visibility_tokenizer.eval.imaging import run_tclean_image
    from visibility_tokenizer.eval.rescued import find_rescued_channels
    from visibility_tokenizer.ms import apply_mask_to_ms, check_scratch_path
    from visibility_tokenizer.ms.flags import read_flag_snapshot
    from visibility_tokenizer.ms.io import ms_chan_freq, ms_dd_ids, ms_fields

    srcs = [Path(flux_cal_ms), Path(phase_cal_ms), Path(target_ms)]
    works = [_field_work_dir(Path(r)) for r in (flux_cal_run, phase_cal_run, target_run)]
    concat = Path(concat)
    out = Path(out_dir)
    check_scratch_path(concat, allow_prefix)
    out.mkdir(parents=True, exist_ok=True)

    names = []
    for p in srcs:
        f = [x["field_name"] for x in ms_fields(str(p))]
        if len(f) != 1:
            raise RuntimeError(f"{p}: expected a single-field MS, found fields {f}")
        names += f
    if not concat.exists():
        casa_concat(vis=[str(p) for p in srcs], concatvis=str(concat), copypointing=False)
    got = [x["field_name"] for x in ms_fields(str(concat))]
    if sorted(got) != sorted(names):
        raise RuntimeError(f"unexpected fields in {concat}: {got}, expected {names}")
    # concat may reorder fields (e.g. by time): look up each role's field id by name
    fids = [got.index(n) for n in names]
    fx, ph, tg = (str(i) for i in fids)
    target = fids[2]

    vis = str(concat)
    dds = ms_dd_ids(vis, field=target)
    report: dict[str, Any] = {"concat": vis, "refant": refant, "fields": names, "field_ids": fids, "images": {}, "target_flag_pct": {}}
    maps: dict[str, Any] = {}

    def image(label: str, **kw: Any) -> Any:
        st, pair = run_tclean_image(concat, target, out / f"img_{label}", dd_ids=dds, label=label,
                                    target_type="target", keep_products=True, pblimit=-0.2, allow_prefix=allow_prefix, **kw)
        report["images"][label] = st.to_dict()
        maps[label] = pair
        return st

    def target_flags() -> dict[int, np.ndarray]:
        return {d: read_flag_snapshot(vis, d, field=target) for d in dds}

    # ---- rflag pass ----
    flagdata(vis=vis, mode="unflag", flagbackup=False)
    run_setjy(concat, fids[0])
    flagdata(vis=vis, mode="tfcrop", field=f"{fx},{ph},{tg}", datacolumn="data",
             timecutoff=tfcrop_cutoff, freqcutoff=tfcrop_cutoff, flagbackup=False)
    _calibrate(vis, "rflag_pre", out, refant, fx, ph, tg)
    flagdata(vis=vis, mode="rflag", field=f"{fx},{ph}", datacolumn="residual", flagbackup=False)
    flagdata(vis=vis, mode="rflag", field=tg, datacolumn="corrected", flagbackup=False)
    _calibrate(vis, "rflag", out, refant, fx, ph, tg)
    fl_r = target_flags()
    report["target_flag_pct"]["rflag"] = _flag_pct(fl_r)
    image("rflag")

    # ---- vistok pass ----
    flagdata(vis=vis, mode="unflag", flagbackup=False)
    run_setjy(concat, fids[0])
    for f, w in zip(fids, works):
        apply_mask_to_ms(concat, w / "04_masks", field=f, native_dir=w / "01_extract",
                         pattern="spw{dd}_vistok.npy", allow_prefix=allow_prefix)
    _calibrate(vis, "vistok", out, refant, fx, ph, tg)
    fl_v = target_flags()
    report["target_flag_pct"]["vistok"] = _flag_pct(fl_v)
    st_v = image("vistok")
    geom = {"imsize": st_v.imsize, "cell_arcsec": st_v.cell_arcsec}

    # ---- on the vistok calibration: shared-clean and vistok-only pixels ----
    apply_mask_to_ms(concat, {d: fl_r[d] | fl_v[d] for d in dds}, dd_ids=dds, field=target,
                     clear_first=True, allow_prefix=allow_prefix)
    image("shared_clean", **geom)
    keep_only = {d: fl_r[d] & ~fl_v[d] for d in dds}
    report["vistok_only_pixels"] = sum(int(a.sum()) for a in keep_only.values())
    report["vistok_only_pct_of_target"] = 100.0 * report["vistok_only_pixels"] / max(
        sum(int(a.size) for a in keep_only.values()), 1)
    apply_mask_to_ms(concat, {d: ~keep_only[d] for d in dds}, dd_ids=dds, field=target,
                     clear_first=True, allow_prefix=allow_prefix)
    image("vistok_only", **geom)

    # ---- rescued channels, vistok flags inside ----
    ch: dict[int, np.ndarray] = {}
    rescued: dict[str, Any] = {"by_spw": {}, "windows_ghz": [], "n_chan": 0, "bandwidth_mhz": 0.0}
    for d in dds:
        f_ghz = ms_chan_freq(vis, d) / 1e9
        ch[d], win = find_rescued_channels(fl_v[d], fl_r[d], f_ghz,
                                           comp_flag_thresh=chan_flag_thresh,
                                           vistok_keep_thresh=vistok_keep_thresh)
        n = int(ch[d].sum())
        if n:
            rescued["by_spw"][str(d)] = np.flatnonzero(ch[d]).tolist()
            rescued["windows_ghz"] += win
            rescued["n_chan"] += n
            rescued["bandwidth_mhz"] += n * float(np.median(np.abs(np.diff(f_ghz)))) * 1e3
    report["rescued_channels"] = rescued
    if rescued["n_chan"]:
        apply_mask_to_ms(concat, {d: fl_v[d] | ~ch[d][None, None, :] for d in dds}, dd_ids=dds,
                         field=target, clear_first=True, allow_prefix=allow_prefix)
        image("rescued_channels", chan_mask_by_dd=ch, ref_bandwidth_ghz=st_v.bandwidth_ghz, **geom)
    else:
        report["images"]["rescued_channels"] = {"ok": False, "error": "no rescued channels"}

    (out / "target_image_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(out / "target_images.npz", **{f"{k}_{n}": a for k, p in maps.items() if p is not None
                                           for n, a in zip(("image", "residual"), p)})
    if plot_fn is not None:
        report["plot"] = str(plot_fn(out / "plots" / "target_compare_rflag.png", report, maps))
    return report


__all__ = ["PANELS", "run_target_image"]
