"""Publication 2x2 Leiden cluster diagnostic plots and breakdown summaries.

Pure NumPy + Matplotlib (never imports ``casatools``, ``aoflagger``, or ``torch``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .style import (
    GRID,
    INK,
    INK_2,
    SURFACE,
    get_matplotlib,
    place_header,
    style_axis,
)

COHERENCE_FLOOR: float = float(math.exp(-0.5))

CATEGORY_ORDER: tuple[str, ...] = (
    "good",
    "RFI (amplitude excess)",
    "RFI (graph closure)",
    "incoherent",
    "antenna / zeros / faint",
)

CATEGORY_COLORS: dict[str, str] = {
    "good": "#6b8fad",
    "RFI (amplitude excess)": "#c93b2b",
    "RFI (graph closure)": "#e07a24",
    "incoherent": "#7b5ea7",
    "antenna / zeros / faint": "#2d7d6e",
}

TOP_RFI_PALETTE: tuple[str, ...] = (
    "#c93b2b",
    "#e07a24",
    "#d4a017",
    "#8e3d6b",
    "#2e8b57",
    "#1f6fb2",
)


def _load_sample_npz(sample: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(sample, Mapping):
        return dict(sample)
    with np.load(Path(sample), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _load_clusterer_npz(clusterer: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(clusterer, Mapping):
        return dict(clusterer)
    with np.load(Path(clusterer), allow_pickle=False) as z:
        out: dict[str, Any] = {}
        for k in z.files:
            arr = z[k]
            if k in ("names", "reasons"):
                raw = json.loads(str(arr.item()))
                out[k] = {int(cid): str(val) for cid, val in raw.items()}
            elif k == "tags":
                raw = json.loads(str(arr.item()))
                out[k] = {int(cid): set(str(t) for t in val) for cid, val in raw.items()}
            elif arr.ndim == 0:
                out[k] = arr.item()
            else:
                out[k] = arr
        return out


def _freq_to_ghz(freq: np.ndarray) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)
    if f.size and float(np.nanmax(f)) > 1e5:
        return f / 1e9
    return f


def _classify_cluster(
    cid: int,
    tags: set[str],
    med_resid: float,
    continuum_hi: float,
) -> str:
    """Map a cluster's structured tags + continuum residual into one display category."""
    if "good" in tags and len(tags) == 1:
        return "good"
    if "RFI" in tags:
        if math.isfinite(med_resid) and med_resid > continuum_hi:
            return "RFI (amplitude excess)"
        return "RFI (graph closure)"
    if tags == {"incoherent"} or ("incoherent" in tags and not ({"antenna", "zeros", "faint", "shadowed"} & tags)):
        return "incoherent"
    return "antenna / zeros / faint"


def summarize_clusters(
    sample_npz: str | Path | Mapping[str, Any],
    clusterer_npz: str | Path | Mapping[str, Any],
    *,
    top_n_rfi: int = 6,
) -> dict[str, Any]:
    """Compute per-cluster statistics, category counts, and top RFI clusters."""
    sample = _load_sample_npz(sample_npz)
    clust = _load_clusterer_npz(clusterer_npz)

    x = np.asarray(sample["x"], dtype=np.float64)
    amp = x[:, 0]
    cos_dphi = x[:, 1]
    sin_dphi = x[:, 2]
    freq_ghz = _freq_to_ghz(sample["freq"])

    lab = np.asarray(clust["lab_sample"], dtype=np.int64)
    cluster_ids = [int(c) for c in np.asarray(clust["cluster_ids"], dtype=np.int64).tolist()]
    names_raw = clust.get("names", {})
    names = {int(k): str(v) for k, v in names_raw.items()}
    tags_raw = clust.get("tags", {})
    tags_map: dict[int, set[str]] = {}
    for cid in cluster_ids:
        if cid in tags_raw:
            tags_map[cid] = set(str(t) for t in tags_raw[cid])
        elif str(cid) in tags_raw:
            tags_map[cid] = set(str(t) for t in tags_raw[str(cid)])
        else:
            nm = names.get(cid, "good")
            tags_map[cid] = {nm}

    slope = float(clust.get("continuum_slope", 0.0))
    intercept = float(clust.get("continuum_intercept", float(np.nanmedian(amp)) if amp.size else 0.0))
    c_lo = float(clust.get("continuum_lo", -0.5))
    c_hi = float(clust.get("continuum_hi", 0.5))

    y_hat = intercept + slope * np.log(np.clip(freq_ghz, 1e-6, None))
    resid = amp - y_hat

    n_total_px = int(lab.size)
    per_cluster: list[dict[str, Any]] = []
    category_cluster_counts: dict[str, int] = {cat: 0 for cat in CATEGORY_ORDER}
    category_pixel_counts: dict[str, int] = {cat: 0 for cat in CATEGORY_ORDER}

    for cid in cluster_ids:
        m = lab == cid
        n_px = int(m.sum())
        if n_px == 0:
            continue
        med_amp = float(np.median(amp[m]))
        med_freq = float(np.median(freq_ghz[m]))
        med_resid = float(np.median(resid[m]))
        m_nz = m & (amp > 0.0)
        if m_nz.any():
            r_k = float(np.hypot(cos_dphi[m_nz].mean(), sin_dphi[m_nz].mean()))
        else:
            r_k = 0.0
        ctags = tags_map.get(cid, {"good"})
        cat = _classify_cluster(cid, ctags, med_resid, c_hi)
        category_cluster_counts[cat] += 1
        category_pixel_counts[cat] += n_px
        per_cluster.append(
            {
                "cluster_id": cid,
                "name": names.get(cid, ",".join(sorted(ctags))),
                "tags": sorted(ctags),
                "category": cat,
                "n_px": n_px,
                "px_pct": 100.0 * n_px / max(n_total_px, 1),
                "med_freq_ghz": med_freq,
                "med_amp": med_amp,
                "med_resid": med_resid,
                "resultant_r": r_k,
            }
        )

    rfi_clusters = sorted(
        (c for c in per_cluster if "RFI" in c["tags"]),
        key=lambda c: c["n_px"],
        reverse=True,
    )

    return {
        "n_samples": n_total_px,
        "n_clusters": len(per_cluster),
        "modularity": float(clust.get("modularity", float("nan"))),
        "resolution": float(clust.get("resolution", float("nan"))),
        "continuum_slope": slope,
        "continuum_intercept": intercept,
        "continuum_lo": c_lo,
        "continuum_hi": c_hi,
        "category_cluster_counts": category_cluster_counts,
        "category_pixel_counts": category_pixel_counts,
        "category_pixel_pct": {
            cat: 100.0 * cnt / max(n_total_px, 1)
            for cat, cnt in category_pixel_counts.items()
        },
        "clusters": per_cluster,
        "top_rfi_clusters": rfi_clusters[: int(top_n_rfi)],
    }


def plot_cluster_diagnostics(
    sample_npz: str | Path | Mapping[str, Any],
    clusterer_npz: str | Path | Mapping[str, Any],
    out_png: str | Path,
    *,
    title: str = "",
    subtitle: str = "",
    tag: str = "",
    paper: bool = True,
    max_scatter_points: int = 40_000,
    top_n_rfi: int = 6,
    dpi: int = 180,
) -> tuple[Path, dict[str, Any]]:
    """Render a 2x2 publication Leiden cluster diagnostic figure.

    Panels:
      (a) 2D PCA projection (``Xp_sample[:, :2]``) colored by physical category.
      (b) Cluster median ``amp_feat`` vs frequency (GHz) with the continuum
          median line fit and the densest 50% range.
      (c) Cluster phase-step resultant ``R_k`` vs median ``amp_feat``
          (size ~ ``log1p(n_px)``) with ``COHERENCE_FLOOR = exp(-0.5)``.
      (d) Frequency vs ``amp_feat`` of sampled tokens colored by the top
          individual RFI cluster IDs (``good`` in muted grey).
    """
    _, plt, _, _ = get_matplotlib()

    sample = _load_sample_npz(sample_npz)
    clust = _load_clusterer_npz(clusterer_npz)
    summary = summarize_clusters(sample, clust, top_n_rfi=top_n_rfi)

    x = np.asarray(sample["x"], dtype=np.float64)
    amp = x[:, 0]
    freq_ghz = _freq_to_ghz(sample["freq"])
    xp = np.asarray(clust["Xp_sample"], dtype=np.float64)
    lab = np.asarray(clust["lab_sample"], dtype=np.int64)
    evr = np.asarray(clust.get("explained_variance_ratio", [np.nan, np.nan]), dtype=np.float64)

    cid_to_cat = {c["cluster_id"]: c["category"] for c in summary["clusters"]}
    n_pts = lab.size
    rng = np.random.default_rng(0)
    if n_pts > max_scatter_points:
        sub_idx = rng.choice(n_pts, size=int(max_scatter_points), replace=False)
        sub_idx.sort()
    else:
        sub_idx = np.arange(n_pts)

    lab_sub = lab[sub_idx]
    xp_sub = xp[sub_idx, :2]
    freq_sub = freq_ghz[sub_idx]
    amp_sub = amp[sub_idx]

    cat_sub = np.array([cid_to_cat.get(int(c), "good") for c in lab_sub], dtype=object)

    fig_w, fig_h = 13.6, 10.2
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), facecolor=SURFACE)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    try:
        for ax in (ax_a, ax_b, ax_c, ax_d):
            style_axis(ax)

        # ---- Panel (a): 2D PCA projection ----
        for cat in CATEGORY_ORDER:
            n_cl = summary["category_cluster_counts"][cat]
            if n_cl == 0:
                continue
            m = cat_sub == cat
            px_pct = summary["category_pixel_pct"][cat]
            is_good = cat == "good"
            ax_a.scatter(
                xp_sub[m, 0],
                xp_sub[m, 1],
                s=3.0 if is_good else 7.0,
                c=CATEGORY_COLORS[cat],
                alpha=0.18 if is_good else 0.72,
                linewidths=0.0,
                rasterized=True,
                zorder=2 if is_good else 4,
                label=cat if paper else f"{cat} ({n_cl} cl, {px_pct:.1f}%)",
            )
        pc1_lbl = (
            f"PC 1 ({100.0 * evr[0]:.1f}% var)"
            if evr.size >= 1 and math.isfinite(float(evr[0]))
            else "PC 1"
        )
        pc2_lbl = (
            f"PC 2 ({100.0 * evr[1]:.1f}% var)"
            if evr.size >= 2 and math.isfinite(float(evr[1]))
            else "PC 2"
        )
        ax_a.set_xlabel(pc1_lbl, fontsize=9, color=INK_2)
        ax_a.set_ylabel(pc2_lbl, fontsize=9, color=INK_2)
        ax_a.set_title(
            "(a)" if paper else f"(a) Latent PCA projection ({summary['n_clusters']} Leiden clusters)",
            fontsize=10,
            color=INK,
            loc="left",
        )
        leg_a = ax_a.legend(
            frameon=True,
            facecolor=SURFACE,
            edgecolor=GRID,
            framealpha=0.92,
            fontsize=7.6,
            labelcolor=INK,
            loc="best",
            markerscale=2.2,
        )
        for h in leg_a.legend_handles:
            h.set_alpha(0.95)

        # ---- Panel (b): Cluster median amp_feat vs frequency + continuum fit ----
        f_min = float(np.nanmin(freq_ghz)) if freq_ghz.size else 1.0
        f_max = float(np.nanmax(freq_ghz)) if freq_ghz.size else 2.0
        f_grid = np.linspace(max(f_min, 1e-3), max(f_max, f_min + 1e-3), 256)
        slope = summary["continuum_slope"]
        intercept = summary["continuum_intercept"]
        c_lo = summary["continuum_lo"]
        c_hi = summary["continuum_hi"]
        y_line = intercept + slope * np.log(f_grid)

        ax_b.fill_between(
            f_grid,
            y_line + c_lo,
            y_line + c_hi,
            color="#6b8fad",
            alpha=0.16,
            zorder=1,
            label="densest 50% range" if paper else f"densest 50% range [{c_lo:+.2f}, {c_hi:+.2f}]",
        )
        ax_b.plot(
            f_grid,
            y_line,
            color=INK,
            lw=1.3,
            ls="--",
            zorder=3,
            label="continuum (median line fit)" if paper else f"continuum (median line fit, a={intercept:.2f}, b={slope:.2f})",
        )
        ax_b.plot(
            f_grid,
            y_line + c_hi,
            color="#c93b2b",
            lw=1.0,
            ls=":",
            zorder=3,
            label="RFI threshold" if paper else "RFI amplitude threshold",
        )

        for cat in CATEGORY_ORDER:
            pts = [c for c in summary["clusters"] if c["category"] == cat]
            if not pts:
                continue
            xs = np.array([c["med_freq_ghz"] for c in pts], dtype=np.float64)
            ys = np.array([c["med_amp"] for c in pts], dtype=np.float64)
            sz = np.array([12.0 + 9.0 * math.log1p(c["n_px"]) for c in pts], dtype=np.float64)
            is_good = cat == "good"
            ax_b.scatter(
                xs,
                ys,
                s=sz,
                c=CATEGORY_COLORS[cat],
                alpha=0.55 if is_good else 0.92,
                edgecolors=INK if not is_good else "none",
                linewidths=0.5,
                zorder=2 if is_good else 5,
            )

        # Annotate top 4 RFI clusters on Panel (b)
        for c in summary["top_rfi_clusters"][:4]:
            ax_b.annotate(
                f"c{c['cluster_id']}",
                (c["med_freq_ghz"], c["med_amp"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.3,
                color=INK,
                fontweight="semibold",
                zorder=6,
            )

        ax_b.set_xlabel("cluster median frequency (GHz)", fontsize=9, color=INK_2)
        ax_b.set_ylabel("cluster median amp_feat  asinh(|V|/r_ref)", fontsize=9, color=INK_2)
        ax_b.set_title(
            "(b)" if paper else "(b) continuum (median line fit) + densest 50% range RFI threshold",
            fontsize=10,
            color=INK,
            loc="left",
        )
        ax_b.legend(
            frameon=True,
            facecolor=SURFACE,
            edgecolor=GRID,
            framealpha=0.92,
            fontsize=7.5,
            labelcolor=INK,
            loc="upper right",
        )

        # ---- Panel (c): Cluster resultant R_k vs median amp_feat ----
        ax_c.axhline(
            COHERENCE_FLOOR,
            color="#7b5ea7",
            lw=1.1,
            ls="--",
            zorder=2,
            label="coherence floor" if paper else f"coherence floor R = exp(-0.5) = {COHERENCE_FLOOR:.3f}",
        )
        for cat in CATEGORY_ORDER:
            pts = [c for c in summary["clusters"] if c["category"] == cat]
            if not pts:
                continue
            xs = np.array([c["med_amp"] for c in pts], dtype=np.float64)
            ys = np.array([c["resultant_r"] for c in pts], dtype=np.float64)
            sz = np.array([12.0 + 9.0 * math.log1p(c["n_px"]) for c in pts], dtype=np.float64)
            is_good = cat == "good"
            ax_c.scatter(
                xs,
                ys,
                s=sz,
                c=CATEGORY_COLORS[cat],
                alpha=0.55 if is_good else 0.92,
                edgecolors=INK if not is_good else "none",
                linewidths=0.5,
                zorder=3 if is_good else 5,
                label=cat,
            )
        ax_c.set_ylim(-0.04, 1.06)
        ax_c.set_xlabel("cluster median amp_feat  asinh(|V|/r_ref)", fontsize=9, color=INK_2)
        ax_c.set_ylabel("cluster phase-step resultant  R_k", fontsize=9, color=INK_2)
        ax_c.set_title(
            "(c)" if paper else "(c) Phase coherence R_k vs amplitude (size ~ log(1 + n_px))",
            fontsize=10,
            color=INK,
            loc="left",
        )
        ax_c.legend(
            frameon=True,
            facecolor=SURFACE,
            edgecolor=GRID,
            framealpha=0.92,
            fontsize=7.5,
            labelcolor=INK,
            loc="lower right",
        )

        # ---- Panel (d): Frequency vs amp_feat colored by top individual RFI clusters ----
        m_good = cat_sub == "good"
        if m_good.any():
            ax_d.scatter(
                freq_sub[m_good],
                amp_sub[m_good],
                s=2.5,
                c="#c7c6be",
                alpha=0.22,
                linewidths=0.0,
                rasterized=True,
                zorder=1,
                label="good" if paper else "good sky",
            )
        top_rfi = summary["top_rfi_clusters"]
        top_ids = {c["cluster_id"] for c in top_rfi}
        m_other_bad = (~m_good) & (~np.isin(lab_sub, list(top_ids)))
        if m_other_bad.any():
            ax_d.scatter(
                freq_sub[m_other_bad],
                amp_sub[m_other_bad],
                s=4.5,
                c="#7d7b72",
                alpha=0.35,
                linewidths=0.0,
                rasterized=True,
                zorder=2,
                label="other non-good" if paper else "other non-good clusters",
            )
        for idx, c in enumerate(top_rfi):
            cid = c["cluster_id"]
            m_c = lab_sub == cid
            if not m_c.any():
                continue
            col = TOP_RFI_PALETTE[idx % len(TOP_RFI_PALETTE)]
            ax_d.scatter(
                freq_sub[m_c],
                amp_sub[m_c],
                s=7.0,
                c=col,
                alpha=0.72,
                linewidths=0.0,
                rasterized=True,
                zorder=4 + idx,
                label=(
                    f"c{cid}, {c['med_freq_ghz']:.3f} GHz"
                    if paper
                    else f"c{cid}: {c['med_freq_ghz']:.3f} GHz ({c['n_px']:,} px)"
                ),
            )
        ax_d.set_xlabel("frequency (GHz)", fontsize=9, color=INK_2)
        ax_d.set_ylabel("amp_feat  asinh(|V|/r_ref)", fontsize=9, color=INK_2)
        ax_d.set_title(
            "(d)" if paper else f"(d) Top {len(top_rfi)} RFI clusters in frequency-amplitude space",
            fontsize=10,
            color=INK,
            loc="left",
        )
        leg_d = ax_d.legend(
            frameon=True,
            facecolor=SURFACE,
            edgecolor=GRID,
            framealpha=0.92,
            fontsize=7.3,
            labelcolor=INK,
            loc="upper right",
            markerscale=2.0,
        )
        for h in leg_d.legend_handles:
            h.set_alpha(0.95)

        default_sub = (
            f"n={summary['n_samples']:,} sampled tokens | "
            f"{summary['n_clusters']} clusters (resolution={summary['resolution']:.1f}, "
            f"modularity={summary['modularity']:.3f}) | "
            f"good={summary['category_cluster_counts']['good']}, "
            f"RFI(amp)={summary['category_cluster_counts']['RFI (amplitude excess)']}, "
            f"RFI(closure)={summary['category_cluster_counts']['RFI (graph closure)']}, "
            f"incoherent={summary['category_cluster_counts']['incoherent']}, "
            f"ant/zeros/faint={summary['category_cluster_counts']['antenna / zeros / faint']}."
        )
        if paper:
            fig.tight_layout(rect=[0.0, 0.0, 1.0, 1.0])
        else:
            top_rect = place_header(
                fig,
                title or "Leiden cluster partitioning and physical RFI identification",
                subtitle or default_sub,
                fig_w,
                fig_h,
                title_fs=12.5,
                subtitle_fs=8.4,
            )
            if tag:
                fig.text(
                    0.012, 0.006, tag, fontsize=7.5, color=INK_2, ha="left", va="bottom"
                )
            fig.tight_layout(rect=[0.0, 0.02, 1.0, min(top_rect, 0.915)])
        out = Path(out_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out, summary
    finally:
        plt.close(fig)


__all__ = [
    "CATEGORY_COLORS",
    "CATEGORY_ORDER",
    "COHERENCE_FLOOR",
    "TOP_RFI_PALETTE",
    "plot_cluster_diagnostics",
    "summarize_clusters",
]
