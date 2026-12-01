"""Flagging precision and residuals in satellite / known RFI allocations, per flagger.

Inputs: one or more finished `vistok benchmark` run dirs; every field work dir
<run>/_work/field*/ is read (labelled <run name>/<field dir> when a run has more
than one field):
  01_extract/spw*_meta.npz      channel frequencies
  04_masks/spw*_<flagger>.npy   pre-calibration masks
  05_benchmark/spectra.npz      calibrated median |C| and model
  02_cluster/{sample_latent,clusterer}.npz

Outputs (in --out):
  rfi_bands.json   per field:
    bands[band][flagger] = {flag_pct, n_chan, n_valid_chan, max_dev, med_dev}
      flag_pct     % of parallel-hand pixels in the band flagged before calibration
      n_valid_chan channels in the band with a calibrated value (edge 5% excluded)
      max_dev      max |C/M - 1| over valid channels in the band
    clusters[c] = {tags, n_px, band_share{band: % of the cluster's pixels}}

Bands are the published allocation edges of each system (MHz). They are
frequency windows only: a flag inside a window is not proof the flag is that emitter.

Run: pixi run -e dev python scripts/rfi_bands.py <run_dir> [more run dirs] --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from visibility_tokenizer.flagger import load_clusterer, load_sample
from visibility_tokenizer.viz.spectra import compute_spw_edge_mask

FLAGGERS = ("tfcrop", "rflag", "aoflagger", "vistok")
EDGE_TRIM_FRAC = 0.05
BANDS_MHZ = {
    "GSM-900 downlink (terrestrial)": (925.0, 960.0),
    "GPS L5 / Galileo E5a": (1164.0, 1189.0),
    "Galileo E5b / BeiDou B2": (1189.0, 1214.0),
    "GPS L2": (1215.0, 1240.0),
    "GLONASS L2": (1240.0, 1256.0),
    "Galileo E6": (1260.0, 1300.0),
    "HI protected band (reference)": (1400.0, 1427.0),
    "Inmarsat MSS downlink": (1525.0, 1559.0),
    "GPS L1 / Galileo E1": (1559.0, 1591.0),
    "GLONASS L1": (1592.0, 1610.0),
    "Iridium": (1616.0, 1626.5),
    "Meteorological satellite downlink": (1670.0, 1710.0),
}


def field_works(run: Path) -> list[tuple[str, Path]]:
    """(label, field work dir) for every field of a run dir."""
    works = sorted((run / "_work").glob("field*"))
    if not works:
        raise RuntimeError(f"{run}: no _work/field* directory")
    if len(works) == 1:
        return [(run.name, works[0])]
    return [(f"{run.name}/{w.name}", w) for w in works]


def band_of(f_mhz: np.ndarray) -> np.ndarray:
    out = np.full(f_mhz.shape, "", dtype=object)
    for name, (lo, hi) in BANDS_MHZ.items():
        out[(f_mhz >= lo) & (f_mhz < hi)] = name
    return out


def run_one(work: Path) -> dict:
    ext, msk = work / "01_extract", work / "04_masks"
    spws = sorted(int(p.name[3:].split("_")[0]) for p in ext.glob("spw*_meta.npz"))
    # flagged pixel counts per band, per flagger
    acc = {b: {f: [0, 0] for f in FLAGGERS} for b in BANDS_MHZ}
    for s in spws:
        with np.load(ext / f"spw{s}_meta.npz") as m:
            f_mhz = np.asarray(m["chan_freq"], dtype=np.float64) / 1e6
        bands = band_of(f_mhz)
        for f in FLAGGERS:
            mm = np.load(msk / f"spw{s}_{f}.npy", mmap_mode="r")
            per_ch = np.asarray(mm.sum(axis=(0, 1)), dtype=np.int64)
            n_per_ch = mm.shape[0] * mm.shape[1]
            for b in BANDS_MHZ:
                sel = bands == b
                acc[b][f][0] += int(per_ch[sel].sum())
                acc[b][f][1] += int(sel.sum()) * n_per_ch

    with np.load(work / "05_benchmark" / "spectra.npz", allow_pickle=False) as z:
        f_mhz = np.asarray(z["freq"], dtype=np.float64) * 1e3
        model = np.asarray(z["model"], dtype=np.float64)
        edge = compute_spw_edge_mask(np.asarray(z["spw_nchan"]).tolist(), edge_trim_frac=EDGE_TRIM_FRAC)
        curves = {f: np.asarray(z[f], dtype=np.float64) for f in FLAGGERS if f in z.files}
    bands = band_of(f_mhz)

    out_b: dict = {}
    for b in BANDS_MHZ:
        sel = (bands == b) & ~edge
        if not acc[b]["vistok"][1]:
            continue
        out_b[b] = {}
        for f in FLAGGERS:
            dev = np.abs(curves[f][sel] / model[sel] - 1.0)
            dev = dev[np.isfinite(dev)]
            out_b[b][f] = {
                "flag_pct": 100.0 * acc[b][f][0] / acc[b][f][1],
                "n_chan": int(sel.sum()),
                "n_valid_chan": int(dev.size),
                "max_dev": float(dev.max()) if dev.size else None,
                "med_dev": float(np.median(dev)) if dev.size else None,
            }

    smp = load_sample(work / "02_cluster" / "sample_latent.npz")
    cl = load_clusterer(work / "02_cluster" / "clusterer.npz")
    lab = np.asarray(cl["lab_sample"], dtype=np.int64)
    fs = np.asarray(smp["freq"], dtype=np.float64)
    fs = fs / 1e6 if np.nanmedian(fs) > 1e6 else fs * 1e3
    nz = np.asarray(smp["x"])[:, 0] > 0
    sb = band_of(fs)
    out_c: dict = {}
    for cid, tags in cl["tags"].items():
        if "RFI" not in set(tags):
            continue
        m = (lab == int(cid)) & nz
        if not m.any():
            continue
        names, counts = np.unique(sb[m], return_counts=True)
        share = {(n or "outside listed bands"): round(100.0 * c / m.sum(), 1) for n, c in zip(names, counts)}
        out_c[f"c{cid}"] = {"tags": sorted(tags), "n_px": int(m.sum()), "band_share": dict(sorted(share.items(), key=lambda kv: -kv[1]))}
    return {"bands": out_b, "clusters": out_c}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="vistok benchmark run dirs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {}
    for run in a.runs:
        for label, work in field_works(run):
            res[label] = run_one(work)
    (a.out / "rfi_bands.json").write_text(json.dumps(res, indent=2) + "\n")
    for label, r in res.items():
        print(f"== {label}")
        for b, d in r["bands"].items():
            row = "  ".join(
                f"{f} {d[f]['flag_pct']:5.1f}% dev {('%.3f' % d[f]['max_dev']) if d[f]['max_dev'] is not None else '  -  '} ({d[f]['n_valid_chan']}/{d[f]['n_chan']})"
                for f in FLAGGERS
            )
            print(f"{b:34s} {row}")
        for c, d in r["clusters"].items():
            print(f"   {c} {d['n_px']:6d}px {d['band_share']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
