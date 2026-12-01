"""In-process AOFlagger (`aoflagger>=3.5`) baseline runner.

Feeds in-memory NumPy arrays via `make_image_set`, strictly splits by
`(scan, baseline, spw)`, pre-masks exact zeros (`V == 0`) and non-finite pixels
in the input `FlagMask`, supports `generic-default` and telescope-matched
(`vla-default`, `meerkat-default`, or explicit `.lua` path) strategies, and
returns a `MaskSet` (`spw{dd}_{label}.npy`).

Lazy-imports `aoflagger` and `casatools` so importing this module works in `dev`/`ms`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import FieldData, MaskSet
from visibility_tokenizer.ms import (
    accounting_from_masks,
    baseline_query,
    keep_corr_indices,
    ms_dd_ids,
)


def _import_aoflagger() -> Any:
    import aoflagger

    return aoflagger


def resolve_strategy(strategy: str = "generic-default") -> dict[str, Any]:
    """Resolve a strategy name or `.lua` path to an on-disk AOFlagger Lua file.

    Supported aliases:
      - `"generic"`, `"generic-default"` -> `TelescopeId.Generic` (`generic-default.lua`)
      - `"vla"`, `"vla-default"`, `"jvla"`, `"jvla-default"` -> `TelescopeId.JVLA` (`jvla-default.lua`)
      - `"meerkat"`, `"meerkat-default"` -> `meerkat-default.lua` if bundled, else
        falls back to `generic-default.lua` with `fallback_used=True`
      - Any existing `.lua` file path on disk, or a filename inside the bundled
        `aoflagger` strategies directory.
    """
    ao = _import_aoflagger()
    fl = ao.AOFlagger()
    req = str(strategy).strip()
    key = req.lower()

    p = Path(req)
    if p.is_file():
        return {
            "requested": req,
            "resolved_path": str(p.resolve()),
            "resolved_name": p.name,
            "fallback_used": False,
            "aoflagger_version": fl.get_version_string(),
        }

    generic_path = Path(fl.find_strategy_file(ao.TelescopeId.Generic))
    strat_dir = generic_path.parent

    if key in ("generic", "generic-default"):
        resolved = generic_path
        fallback = False
    elif key in ("vla", "vla-default", "jvla", "jvla-default"):
        resolved = Path(fl.find_strategy_file(ao.TelescopeId.JVLA))
        fallback = False
    elif key in ("meerkat", "meerkat-default"):
        cand = strat_dir / "meerkat-default.lua"
        if cand.is_file():
            resolved = cand
            fallback = False
        else:
            resolved = generic_path
            fallback = True
    else:
        cand = strat_dir / (req if req.endswith(".lua") else f"{req}.lua")
        if cand.is_file():
            resolved = cand
            fallback = False
        else:
            raise FileNotFoundError(
                f"AOFlagger strategy {strategy!r} not found as a file or in {strat_dir}"
            )

    return {
        "requested": req,
        "resolved_path": str(resolved.resolve()),
        "resolved_name": resolved.name,
        "fallback_used": fallback,
        "aoflagger_version": fl.get_version_string(),
    }


def run_aoflagger_on_arrays(
    vis: np.ndarray,
    time: np.ndarray,
    ant1: np.ndarray,
    ant2: np.ndarray,
    scan: np.ndarray,
    *,
    strategy: str = "generic-default",
    initial_flag: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run AOFlagger in-memory on one SPW's visibility array `(nrow, npol, nchan)`.

    - Splits strictly by `(scan, ant1, ant2)` and orders each group by `time`.
    - Pre-masks exact zeros (`V == 0`) and non-finite pixels in the input
      `FlagMask` (plus `initial_flag` when given).
    - Feeds `(n_chan, n_time)` float32 real/imag planes into `make_image_set`.
    - Returns `(mask, strategy_info)` where `mask` is `(nrow, npol, nchan)` bool.
    """
    vis_arr = np.asarray(vis)
    if vis_arr.ndim != 3:
        raise ValueError(f"vis must be 3D (nrow, npol, nchan), got shape {vis_arr.shape}")
    nrow, npol, nchan = vis_arr.shape
    time_arr = np.asarray(time, dtype=np.float64)
    ant1_arr = np.asarray(ant1, dtype=np.int64)
    ant2_arr = np.asarray(ant2, dtype=np.int64)
    scan_arr = np.asarray(scan, dtype=np.int64)

    if not (len(time_arr) == len(ant1_arr) == len(ant2_arr) == len(scan_arr) == nrow):
        raise ValueError("time, ant1, ant2, scan must all have length nrow")

    init_arr: np.ndarray | None = None
    if initial_flag is not None:
        init_arr = np.asarray(initial_flag, dtype=bool)
        if init_arr.shape != vis_arr.shape:
            raise ValueError(
                f"initial_flag shape {init_arr.shape} != vis shape {vis_arr.shape}"
            )

    strat_info = resolve_strategy(strategy)
    ao = _import_aoflagger()
    fl = ao.AOFlagger()
    strat = fl.load_strategy_file(strat_info["resolved_path"])

    out_mask = np.zeros((nrow, npol, nchan), dtype=bool)
    if nrow == 0 or nchan == 0 or npol == 0:
        return out_mask, strat_info

    # Group strictly by (scan, ant1, ant2), sorted by time within each group
    order = np.lexsort((time_arr, ant2_arr, ant1_arr, scan_arr))
    s_scan = scan_arr[order]
    s_a1 = ant1_arr[order]
    s_a2 = ant2_arr[order]

    # Find group boundaries where (scan, ant1, ant2) changes
    change = np.empty(nrow, dtype=bool)
    change[0] = True
    if nrow > 1:
        change[1:] = (
            (s_scan[1:] != s_scan[:-1])
            | (s_a1[1:] != s_a1[:-1])
            | (s_a2[1:] != s_a2[:-1])
        )
    starts = np.flatnonzero(change)
    stops = np.append(starts[1:], nrow)

    n_groups = len(starts)
    for lo, hi in zip(starts.tolist(), stops.tolist()):
        row_idx = order[lo:hi]
        n_time = len(row_idx)
        vg = vis_arr[row_idx]  # (n_time, npol, nchan)
        zero_or_bad = (~np.isfinite(vg)) | (vg == 0)
        if init_arr is not None:
            pre_3d = zero_or_bad | init_arr[row_idx]
        else:
            pre_3d = zero_or_bad

        # Shared 2D input FlagMask: shape (n_chan, n_time)
        pre_2d = np.any(pre_3d, axis=1).T.copy()  # (n_chan, n_time)

        if pre_2d.all():
            out_mask[row_idx] = True
            continue

        # Build ImageSet: width=n_time, height=n_chan, image_count=2*npol
        img_set = fl.make_image_set(n_time, nchan, 2 * npol)
        for p in range(npol):
            plane = vg[:, p, :].T  # (n_chan, n_time)
            re_buf = np.where(np.isfinite(plane.real), plane.real, 0.0).astype(
                np.float32, copy=False
            )
            im_buf = np.where(np.isfinite(plane.imag), plane.imag, 0.0).astype(
                np.float32, copy=False
            )
            img_set.set_image_buffer(2 * p, np.ascontiguousarray(re_buf))
            img_set.set_image_buffer(2 * p + 1, np.ascontiguousarray(im_buf))

        fm = fl.make_flag_mask(n_time, nchan, False)
        fm.set_buffer(np.ascontiguousarray(pre_2d, dtype=bool))
        res_fm = strat.run(img_set, fm)
        res_2d = np.asarray(res_fm.get_buffer(), dtype=bool)  # (n_chan, n_time)
        # Broadcast 2D result across pols and preserve exact-zero / initial flags
        out_mask[row_idx] = res_2d.T[:, None, :] | pre_3d

    info = dict(strat_info)
    info["n_scan_baseline_groups"] = int(n_groups)
    return out_mask, info


def run_aoflagger(
    source: FieldData | str | Path,
    out_dir: str | Path,
    *,
    field: int = 0,
    dd_ids: Sequence[int] | None = None,
    strategy: str = "generic-default",
    label: str = "aoflagger",
    data_column: str = "DATA",
) -> MaskSet:
    """Run AOFlagger on a `FieldData` extraction directory or directly on an MS.

    Splits strictly by `(scan, baseline, spw)`, pre-masks exact zeros (`V == 0`),
    saves `spw{dd}_{label}.npy` masks under `out_dir`, computes `FlagAccounting`,
    and returns a `MaskSet`.
    """
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    spw_files: dict[int, str] = {}
    masks_by_dd: dict[int, np.ndarray] = {}
    live_by_dd: dict[int, np.ndarray] = {}
    last_info: dict[str, Any] = {}
    total_groups = 0

    if isinstance(source, FieldData):
        target_dds = list(source.dd_ids) if dd_ids is None else [int(d) for d in dd_ids]
        native = source.native_path
        for dd in target_dds:
            vis_path = native / f"spw{dd}_vis.npy"
            meta_path = native / f"spw{dd}_meta.npz"
            if not (vis_path.exists() and meta_path.exists()):
                continue
            vis = np.load(vis_path, mmap_mode="r")
            meta = np.load(meta_path, allow_pickle=False)
            mask, info = run_aoflagger_on_arrays(
                vis,
                meta["time"],
                meta["ant1"],
                meta["ant2"],
                meta["scan"],
                strategy=strategy,
            )
            last_info = info
            total_groups += int(info.get("n_scan_baseline_groups", 0))
            p = outdir / f"spw{dd}_{label}.npy"
            np.save(p, mask)
            spw_files[dd] = str(p.resolve())
            masks_by_dd[dd] = mask
            live_by_dd[dd] = np.isfinite(vis) & (vis != 0)
        src_desc = str(native)
    else:
        from casatools import table

        ms_str = str(Path(source).resolve())
        field_i = int(field)
        target_dds = ms_dd_ids(ms_str, field=field_i) if dd_ids is None else [int(d) for d in dd_ids]
        for dd in target_dds:
            t = table()
            t.open(ms_str)
            sub = None
            try:
                sub = t.query(baseline_query(dd, field=field_i))
                if sub.nrows() == 0:
                    continue
                raw = sub.getcol(data_column)  # (ncorr, nchan, nrow)
                keep = keep_corr_indices(raw.shape[0])
                vis = np.transpose(raw[keep], (2, 0, 1)).astype(np.complex64, copy=False)
                time_col = np.asarray(sub.getcol("TIME"), dtype=np.float64)
                ant1_col = np.asarray(sub.getcol("ANTENNA1"), dtype=np.int64)
                ant2_col = np.asarray(sub.getcol("ANTENNA2"), dtype=np.int64)
                scan_col = (
                    np.asarray(sub.getcol("SCAN_NUMBER"), dtype=np.int64)
                    if "SCAN_NUMBER" in sub.colnames()
                    else np.zeros(len(time_col), dtype=np.int64)
                )
            finally:
                if sub is not None:
                    sub.close()
                t.close()

            mask, info = run_aoflagger_on_arrays(
                vis,
                time_col,
                ant1_col,
                ant2_col,
                scan_col,
                strategy=strategy,
            )
            last_info = info
            total_groups += int(info.get("n_scan_baseline_groups", 0))
            p = outdir / f"spw{dd}_{label}.npy"
            np.save(p, mask)
            spw_files[dd] = str(p.resolve())
            masks_by_dd[dd] = mask
            live_by_dd[dd] = np.isfinite(vis) & (vis != 0)
        src_desc = ms_str

    accounting = accounting_from_masks(label, masks_by_dd, live_masks=live_by_dd)
    provenance = {
        "baseline": "aoflagger",
        "source": src_desc,
        "strategy_requested": last_info.get("requested", strategy),
        "strategy_resolved": last_info.get("resolved_name"),
        "strategy_path": last_info.get("resolved_path"),
        "strategy_fallback_used": last_info.get("fallback_used", False),
        "aoflagger_version": last_info.get("aoflagger_version"),
        "total_scan_baseline_groups": total_groups,
        "stage": "pre_cal",
    }
    mask_set = MaskSet(
        label=label,
        mask_dir=str(outdir.resolve()),
        spw_files=spw_files,
        accounting=accounting,
        provenance=provenance,
    )
    mask_set.write_json(outdir / f"{label}_maskset.json")
    return mask_set


__all__ = [
    "resolve_strategy",
    "run_aoflagger",
    "run_aoflagger_on_arrays",
]
