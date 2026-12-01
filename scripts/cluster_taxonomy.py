"""Measured signatures of the largest RFI-tagged Leiden clusters.

Inputs: one or more vistok run dirs, each read at <run>/_work/field*/02_cluster/
  {sample_latent,clusterer}.npz; every field work dir is measured, labelled
  <run name>/<field dir> when a run has more than one field.
Outputs (in --out):
  cluster_taxonomy.json   every RFI-tagged cluster (amplitude or closure) with its measures
  cluster_taxonomy.tex    deluxetable rows for the TOP_N largest per dataset

Per cluster k (sampled pixels only, exact zeros excluded):
  freq_med, freq_iqr   median and interquartile range of frequency (GHz)
  b_ratio              median baseline length / median over all nonzero sample pixels
  amp_med              median asinh(|V| / r_ref)
  r_k                  |mean(cos dphi + i sin dphi)|
  cos_med              median cos dphi
  duty_pct             % of the field's sampled integrations holding >= 1 pixel of k
  px_pct               % of all sample pixels in k

Run: pixi run -e dev python scripts/cluster_taxonomy.py <run_dir> [more run dirs] --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from visibility_tokenizer.flagger import load_clusterer, load_sample

TOP_N = 6  # same count as panel (d) of the cluster diagnostic figure


def field_works(run: Path) -> list[tuple[str, Path]]:
    """(label, field work dir) for every field of a run dir."""
    works = sorted((run / "_work").glob("field*"))
    if not works:
        raise RuntimeError(f"{run}: no _work/field* directory")
    if len(works) == 1:
        return [(run.name, works[0])]
    return [(f"{run.name}/{w.name}", w) for w in works]


def measure(work: Path) -> list[dict]:
    s = load_sample(work / "02_cluster" / "sample_latent.npz")
    c = load_clusterer(work / "02_cluster" / "clusterer.npz")
    lab = np.asarray(c["lab_sample"], dtype=np.int64)
    x = np.asarray(s["x"], dtype=np.float64)
    freq = np.asarray(s["freq"], dtype=np.float64)
    if np.nanmedian(freq) > 1e6:
        freq = freq / 1e9
    bl = np.asarray(s["bl_len"], dtype=np.float64)
    tm = np.asarray(s["time"], dtype=np.float64)
    nz = x[:, 0] > 0.0
    bl_med_all = float(np.median(bl[nz]))
    n_times = len(np.unique(tm))
    rows = []
    for cid, tags in c["tags"].items():
        tags = set(tags)
        if "RFI" not in tags:
            continue
        m = (lab == int(cid)) & nz
        if not m.any():
            continue
        q25, q50, q75 = np.percentile(freq[m], [25, 50, 75])
        rows.append(
            {
                "cluster": int(cid),
                "tags": sorted(tags),
                "name": str(c["names"][cid]),
                "n_px": int(m.sum()),
                "px_pct": float(m.sum() / len(lab) * 100.0),
                "freq_med": float(q50),
                "freq_iqr": float(q75 - q25),
                "b_ratio": float(np.median(bl[m]) / bl_med_all),
                "amp_med": float(np.median(x[m, 0])),
                "r_k": float(np.hypot(x[m, 1].mean(), x[m, 2].mean())),
                "cos_med": float(np.median(x[m, 1])),
                "duty_pct": float(len(np.unique(tm[m])) / n_times * 100.0),
            }
        )
    rows.sort(key=lambda r: -r["n_px"])
    return rows


def tex_row(label: str, r: dict) -> str:
    tag = ", ".join(t for t in r["tags"] if t != "zeros")
    return (
        f"{label} & \\texttt{{c{r['cluster']}}} & {tag} & "
        f"{r['freq_med']:.3f} ({r['freq_iqr']:.3f}) & {r['b_ratio']:.2f} & "
        f"{r['amp_med']:.2f} / {r['r_k']:.2f} / ${r['cos_med']:+.2f}$ & "
        f"{r['duty_pct']:.1f} & {r['px_pct']:.2f} \\\\"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="vistok run dirs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    allrows: dict[str, list[dict]] = {}
    tex: list[str] = []
    for run in a.runs:
        for label, work in field_works(run):
            rows = measure(work)
            allrows[label] = rows
            tex.extend(tex_row(label, r) for r in rows[:TOP_N])
    (a.out / "cluster_taxonomy.json").write_text(json.dumps(allrows, indent=2) + "\n")
    (a.out / "cluster_taxonomy.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
