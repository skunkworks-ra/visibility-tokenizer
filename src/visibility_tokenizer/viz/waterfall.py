"""Streaming baseline waterfall and round-trip diagnostic plots.

Pure NumPy + Matplotlib (never imports ``casatools`` or ``aoflagger``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .style import (
    INK,
    INK_2,
    SURFACE,
    WATERFALL_PALETTE,
    display_name,
    get_matplotlib,
    method_color,
    place_header,
    style_axis,
)


def _amp_2d(arr: np.ndarray, name: str, pol: int = 0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        if not (0 <= pol < a.shape[2]):
            raise ValueError(
                f"pol={pol} out of bounds for {name} with shape {a.shape}"
            )
        return a[..., pol]
    raise ValueError(f"{name} must be 2D (R, C) or 3D (R, C, P), got shape {a.shape}")


def _resolve_baseline_name(
    ant1: int,
    ant2: int,
    ant_names: Sequence[str] | None,
    meta: Mapping[str, np.ndarray] | None = None,
) -> str:
    names: Sequence[str] | None = ant_names
    if names is None and meta is not None and "ant_names" in meta:
        names = [str(x) for x in meta["ant_names"]]
    if names is not None and 0 <= ant1 < len(names) and 0 <= ant2 < len(names):
        return f"{names[ant1]}-{names[ant2]}"
    return f"ant{ant1}-ant{ant2}"


def plot_baseline_mask_comparison(
    native_dir: str | Path,
    masks: Sequence[tuple[str, str | Path | None, str | None]],
    ant1: int,
    ant2: int,
    out_path: str | Path,
    *,
    pol: int = 0,
    ant_names: Sequence[str] | None = None,
    chan_block: int = 128,
    title: str = "",
    tag: str = "",
    dpi: int = 120,
    paper: bool = True,
) -> tuple[Path, dict[str, tuple[int, int]]]:
    """Streaming 128-ch ``mmap_mode='r'`` baseline waterfall + median ``|DATA|`` + flag %.

    Ported from ``scripts/baseline_maps.py:compare_masks``, handling unequal SPW
    integration counts via timestamp union (``all_times`` + ``searchsorted``).

    Parameters
    ----------
    native_dir:
        Directory containing ``spw{dd}_vis.npy`` and ``spw{dd}_meta.npz``.
    masks:
        Sequence of ``(label, mask_dir, suffix)`` tuples. Each mask file is
        ``<mask_dir>/spw{dd}_{suffix}.npy`` of shape ``(nrow, npol, nchan)`` bool.
        Pass ``(label, None, None)`` for an unflagged ("none") baseline panel.
    ant1, ant2:
        Integer antenna indices defining the baseline to display in the waterfall.
    out_path:
        Output PNG file path.
    pol:
        Parallel-hand polarization index (0 or 1).
    ant_names:
        Optional antenna name list; if omitted, read from ``spw*_meta.npz`` if present.
    chan_block:
        Channel chunk width for streaming memory-mapped median & flag-fraction computation.

    Returns
    -------
    (written_path, totals) where ``totals[label] = (flagged_pixels, total_pixels)``.
    """
    _, plt, _, _ = get_matplotlib()
    from matplotlib.colors import LogNorm

    d = Path(native_dir)
    spws = sorted(
        int(q.name[3:].split("_")[0]) for q in d.glob("spw*_meta.npz")
    )
    if not spws:
        raise ValueError(f"No spw*_meta.npz files found in {d}")
    if not masks:
        raise ValueError("masks sequence must be non-empty")

    metas: dict[int, dict[str, np.ndarray]] = {}
    for s in spws:
        with np.load(d / f"spw{s}_meta.npz") as z:
            metas[s] = {k: np.array(z[k]) for k in z.files}

    order = sorted(spws, key=lambda s: float(metas[s]["chan_freq"][0]))
    bl_name = _resolve_baseline_name(ant1, ant2, ant_names, metas[order[0]])

    sels: dict[int, np.ndarray] = {}
    t_parts: list[np.ndarray] = []
    for s in order:
        meta = metas[s]
        a1, a2, tm = meta["ant1"], meta["ant2"], meta["time"]
        sel = np.nonzero(
            ((a1 == ant1) & (a2 == ant2)) | ((a1 == ant2) & (a2 == ant1))
        )[0]
        sel = sel[np.argsort(tm[sel])]
        sels[s] = sel
        if sel.size:
            t_parts.append(tm[sel])
    all_times = (
        np.unique(np.concatenate(t_parts)) if t_parts else np.empty(0, dtype=np.float64)
    )

    freq_parts: list[np.ndarray] = []
    spec: dict[str, list[np.ndarray]] = {m[0]: [] for m in masks}
    frac: dict[str, list[np.ndarray]] = {m[0]: [] for m in masks}
    wf: dict[str, list[np.ndarray]] = {m[0]: [] for m in masks}
    totals: dict[str, list[int]] = {m[0]: [0, 0] for m in masks}
    step = max(1, int(chan_block))

    for s in order:
        meta = metas[s]
        tm = meta["time"]
        vis_mm = np.load(d / f"spw{s}_vis.npy", mmap_mode="r")
        _, _, n_ch = vis_mm.shape
        sel = sels[s]
        t_idx = (
            np.searchsorted(all_times, tm[sel])
            if sel.size
            else np.empty(0, dtype=np.int64)
        )
        amp_sel = (
            np.abs(np.asarray(vis_mm[sel, pol, :]))
            if sel.size
            else np.empty((0, n_ch), dtype=np.float32)
        )
        zero_sel = amp_sel == 0
        freq_parts.append(meta["chan_freq"] / 1e9)

        for label, mdir, suffix in masks:
            if mdir is None:
                m_mm = None
            else:
                m_path = Path(mdir) / f"spw{s}_{suffix}.npy"
                m_mm = np.load(m_path, mmap_mode="r")
                if m_mm.shape != vis_mm.shape:
                    raise ValueError(
                        f"{label} spw {s}: mask shape {m_mm.shape} != data shape {vis_mm.shape}"
                    )

            sp_ch = np.full(n_ch, np.nan, dtype=np.float64)
            fr_ch = np.zeros(n_ch, dtype=np.float64)
            for c0 in range(0, n_ch, step):
                c1 = min(c0 + step, n_ch)
                a_blk = np.abs(np.asarray(vis_mm[:, :, c0:c1]))
                z_blk = a_blk == 0
                if m_mm is None:
                    m_blk = np.zeros_like(z_blk, dtype=bool)
                else:
                    m_blk = np.asarray(m_mm[:, :, c0:c1], dtype=bool)
                bad_blk = m_blk | z_blk
                clean_blk = np.where(bad_blk, np.nan, a_blk)
                has_fin = np.any(np.isfinite(clean_blk), axis=(0, 1))
                if np.any(has_fin):
                    sp_ch[c0:c1][has_fin] = np.nanmedian(
                        clean_blk[:, :, has_fin], axis=(0, 1)
                    )
                fr_ch[c0:c1] = m_blk.mean(axis=(0, 1))
                totals[label][0] += int(m_blk.sum())
                totals[label][1] += int(m_blk.size)

            spec[label].append(sp_ch)
            frac[label].append(fr_ch)

            grid = np.full((len(all_times), n_ch), np.nan, dtype=np.float32)
            if sel.size:
                m_sel = (
                    np.zeros_like(zero_sel, dtype=bool)
                    if m_mm is None
                    else np.asarray(m_mm[sel, pol, :], dtype=bool)
                )
                grid[t_idx] = np.where(m_sel | zero_sel, np.nan, amp_sel)
            wf[label].append(grid)

    freq = np.concatenate(freq_parts)
    x = np.arange(freq.size)
    nch = [int(metas[s]["chan_freq"].size) for s in order]
    starts = np.concatenate([[0], np.cumsum(nch)[:-1]])

    n_masks = len(masks)
    fig_w = 16.0
    fig_h = 4.2 + 2.2 * n_masks
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    try:
        top_rect = 0.99 if paper else place_header(
            fig,
            title or "Raw DATA after each mask (no calibration applied)",
            f"{d}. Masks: "
            + "; ".join(
                f"{display_name(lab)} {100.0 * t[0] / max(t[1], 1):.2f}% flagged"
                for lab, t in totals.items()
            ),
            fig_w,
            fig_h,
            title_fs=12.5,
            subtitle_fs=8.5,
        )
        gs = fig.add_gridspec(
            2 + n_masks,
            1,
            height_ratios=[2.2, 1.2] + [1.6] * n_masks,
            hspace=0.35,
            left=0.055,
            right=0.985,
            top=top_rect - 0.015,
            bottom=0.075,
        )

        ax_spec = fig.add_subplot(gs[0])
        style_axis(ax_spec)
        for idx, (label, _, _) in enumerate(masks):
            c = method_color(label, idx)
            ax_spec.plot(
                x,
                np.concatenate(spec[label]),
                color=c,
                lw=1.1,
                label=display_name(label),
            )
        ax_spec.set_yscale("log")
        if paper:
            ax_spec.set_ylabel("median |V|", fontsize=9, color=INK_2)
        else:
            ax_spec.set_title(
                "Median |DATA| over every baseline, both pols, unflagged pixels",
                loc="left",
                fontsize=10,
                color=INK,
            )
        ax_spec.legend(frameon=False, fontsize=8, ncol=n_masks, labelcolor=INK)
        ax_spec.set_xlim(0, max(int(x[-1]), 1))
        ax_spec.set_xticks(starts, [])

        ax_frac = fig.add_subplot(gs[1])
        style_axis(ax_frac)
        for idx, (label, _, _) in enumerate(masks):
            c = method_color(label, idx)
            ax_frac.plot(x, 100.0 * np.concatenate(frac[label]), color=c, lw=1.1)
        ax_frac.set_ylim(0.0, 100.0)
        ax_frac.set_xlim(0, max(int(x[-1]), 1))
        ax_frac.set_xticks(starts, [])
        if paper:
            ax_frac.set_ylabel("flagged (%)", fontsize=9, color=INK_2)
        else:
            ax_frac.set_title("% flagged per channel", loc="left", fontsize=10, color=INK)

        allwf = np.concatenate(wf[masks[0][0]], axis=1)
        ok = allwf[np.isfinite(allwf) & (allwf > 0)]
        if ok.size:
            vmin = float(np.percentile(ok, 1.0))
            vmax = float(ok.max())
            if vmax <= vmin:
                vmax = vmin * 10.0 + 1e-6
            norm = LogNorm(vmin=max(vmin, 1e-12), vmax=vmax)
        else:
            norm = None

        last_ax = ax_frac
        for i, (label, _, _) in enumerate(masks):
            ax_w = fig.add_subplot(gs[2 + i])
            last_ax = ax_w
            w = np.concatenate(wf[label], axis=1)
            if w.shape[0] > 0:
                ax_w.pcolormesh(
                    x,
                    np.arange(w.shape[0]),
                    w,
                    norm=norm,
                    cmap="magma",
                    shading="auto",
                )
            ax_w.set_facecolor("white")
            ax_w.set_xlim(0, max(int(x[-1]), 1))
            ax_w.set_title(
                display_name(label) if paper else f"{bl_name} pol {pol}, {display_name(label)}: blank is flagged",
                loc="left",
                fontsize=10,
                color=INK,
            )
            ax_w.set_ylabel("integration", fontsize=8, color=INK_2)
            ax_w.set_xticks(
                starts,
                [f"{freq[j]:.3f}" for j in starts] if i == n_masks - 1 else [],
                rotation=90,
                fontsize=7,
            )

        last_ax.set_xlabel(
            "SPW start frequency (GHz)" if paper else "frequency at SPW start (GHz), stitched",
            color=INK_2,
            fontsize=9,
        )
        if tag and not paper:
            fig.text(
                0.012, 0.008, tag, fontsize=7.5, color=INK_2, ha="left", va="bottom"
            )

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out, {k: (v[0], v[1]) for k, v in totals.items()}
    finally:
        plt.close(fig)


def plot_roundtrip_waterfall(
    out_path: str | Path,
    raw_amp: np.ndarray,
    ok: np.ndarray,
    labels: np.ndarray,
    names: Mapping[int, str],
    freq_ghz: np.ndarray,
    flag_grid: np.ndarray | None = None,
    surv_amp: np.ndarray | None = None,
    spw_col: np.ndarray | None = None,
    *,
    ref_sizes: Mapping[int, int] | None = None,
    block: Mapping[int, int] | None = None,
    ylabel: str = "row",
    yext: tuple[float, float] | None = None,
    ytick: np.ndarray | None = None,
    pol: int = 0,
    pol_label: str | None = None,
    flag_source: str | None = None,
    title: str = "",
    tag: str = "",
    dpi: int = 140,
) -> Path:
    """Plot a 2-panel or 4-panel rows x frequency round-trip waterfall."""
    matplotlib, plt, ListedColormap, Patch = get_matplotlib()

    ok_b = np.asarray(ok, dtype=bool)
    if ok_b.ndim != 2:
        raise ValueError(f"ok must be 2D (R, C), got shape {ok_b.shape}")
    R, C = ok_b.shape

    raw_2d = _amp_2d(raw_amp, "raw_amp", pol=pol)
    if raw_2d.shape != (R, C):
        raise ValueError(f"raw_amp 2D shape {raw_2d.shape} != ok shape {(R, C)}")

    lab_arr = np.asarray(labels, dtype=np.int64)
    if lab_arr.shape != (R, C):
        raise ValueError(f"labels shape {lab_arr.shape} != ok shape {(R, C)}")

    freq = np.asarray(freq_ghz, dtype=np.float64)
    if freq.shape != (C,):
        raise ValueError(f"freq_ghz shape {freq.shape} != ({C},)")

    spw_arr: np.ndarray | None = None
    if spw_col is not None:
        spw_arr = np.asarray(spw_col, dtype=np.int64)
        if spw_arr.shape != (C,):
            raise ValueError(f"spw_col has shape {spw_arr.shape}, expected ({C},)")

    ytick_arr: np.ndarray | None = None
    if ytick is not None:
        ytick_arr = np.asarray(ytick, dtype=np.float64)
        if ytick_arr.shape != (R,):
            raise ValueError(f"ytick has shape {ytick_arr.shape}, expected ({R},)")

    fl_b = None
    if flag_grid is not None:
        fl_b = np.asarray(flag_grid, dtype=bool)
        if fl_b.shape != (R, C):
            raise ValueError(f"flag_grid shape {fl_b.shape} != ok shape {(R, C)}")

    surv_2d = _amp_2d(surv_amp, "surv_amp", pol=pol) if surv_amp is not None else raw_2d
    if surv_2d.shape != (R, C):
        raise ValueError(f"surv_amp 2D shape {surv_2d.shape} != ok shape {(R, C)}")

    norm_names = {int(k): str(v) for k, v in names.items()}
    ref = {int(k): int(v) for k, v in (ref_sizes or {}).items()}
    ids = sorted(c for c in norm_names if c >= 0)
    if block is None:
        blk = {c: (-2 if norm_names[c] == "good" else c) for c in ids}
    else:
        blk = {int(k): int(v) for k, v in block.items()}

    members: dict[int, list[int]] = {}
    for c in ids:
        members.setdefault(blk.get(c, c), []).append(c)

    local_px = {b: int((np.isin(lab_arr, m) & ok_b).sum()) for b, m in members.items()}
    px = {b: sum(ref.get(c, 0) for c in m) for b, m in members.items()}
    good = [b for b, m in members.items() if any(norm_names[c] == "good" for c in m)]
    bad_active = sorted(
        (b for b in members if b not in good and local_px[b] > 0),
        key=lambda b: (local_px[b], px[b]),
        reverse=True,
    )
    units = [b for b in good if local_px[b] > 0 or not bad_active] + bad_active
    big, rest = units[: len(WATERFALL_PALETTE)], units[len(WATERFALL_PALETTE) :]
    rest_ids = [c for b in rest for c in members[b]]

    groups = [lab_arr == -1] + [np.isin(lab_arr, members[b]) for b in big]
    colors = ["#c9c8c0"] + list(WATERFALL_PALETTE[: len(big)])
    if rest_ids:
        groups.append(np.isin(lab_arr, rest_ids))
        colors.append("#5c5b52")

    code = np.full((R, C), np.nan, dtype=np.float64)
    for idx, mask in enumerate(groups):
        code[mask & ok_b] = float(idx)

    cm_clusters = ListedColormap(colors).with_extremes(bad="#ffffff")
    cm_vis = matplotlib.colormaps["viridis"].with_extremes(bad="#ffffff")

    n_panels = 4 if fl_b is not None else 2
    fig_w = 16.5
    fig_h = 15.5 if n_panels == 4 else 9.8
    plab = pol_label if pol_label is not None else f"pol {pol}"
    y0, y1 = yext if yext is not None else (float(R), 0.0)
    ext = (0.0, float(C), float(y0), float(y1))

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    try:
        top_rect = place_header(
            fig,
            title or f"Visibility round-trip waterfall ({plab})",
            "",
            fig_w,
            fig_h,
            title_fs=11.0,
        )
        gs = fig.add_gridspec(
            n_panels,
            2,
            width_ratios=[1.0, 0.27],
            wspace=0.02,
            hspace=0.22,
            left=0.055,
            right=0.985,
            top=top_rect - 0.02,
            bottom=0.075,
        )
        axes = [fig.add_subplot(gs[0, 0])]
        for i in range(1, n_panels):
            axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0], sharey=axes[0]))
        side = [fig.add_subplot(gs[i, 1]) for i in range(n_panels)]
        for s_ax in side:
            s_ax.axis("off")

        raw_vis = np.where(ok_b, raw_2d, np.nan)
        fin_raw = raw_vis[np.isfinite(raw_vis)]
        if fin_raw.size:
            vmin = float(np.min(fin_raw))
            vmax = float(np.max(fin_raw))
            if vmax <= vmin:
                vmin, vmax = vmin - 0.5, vmax + 0.5
        else:
            vmin, vmax = 0.0, 1.0

        im1 = axes[0].imshow(
            raw_vis,
            aspect="auto",
            cmap=cm_vis,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            extent=ext,
        )
        fig.colorbar(im1, cax=side[0].inset_axes([0.0, 0.0, 0.06, 1.0])).set_label(
            f"asinh(|V| / noise), {plab}", color=INK_2, fontsize=8
        )
        axes[0].set_title(
            f"1. Input visibilities: asinh(|V| / noise), {plab}"
            + ("  (dashed lines = SPW boundaries)" if spw_col is not None else ""),
            color=INK,
            fontsize=9.5,
            loc="left",
        )

        axes[1].imshow(
            code,
            aspect="auto",
            cmap=cm_clusters,
            vmin=-0.5,
            vmax=len(colors) - 0.5,
            interpolation="nearest",
            extent=ext,
        )
        axes[1].set_title(
            "2. Forward cluster map",
            color=INK,
            fontsize=9.5,
            loc="left",
        )

        legend_handles = [Patch(facecolor="#c9c8c0", label="unassigned")]
        for idx, b in enumerate(big):
            m = members[b]
            lbl = "good" if b in good else (norm_names[m[0]] if m else str(b))
            legend_handles.append(
                Patch(facecolor=WATERFALL_PALETTE[idx], label=f"{lbl} ({local_px[b]:,})")
            )
        if rest_ids:
            legend_handles.append(
                Patch(facecolor="#5c5b52", label=f"other ({len(rest)} clusters)")
            )
        side[1].legend(
            handles=legend_handles,
            loc="upper left",
            frameon=False,
            fontsize=7.5,
            labelcolor=INK,
        )

        if fl_b is not None:
            flag_cmap = ListedColormap(["#eef2f6", "#c93b2b"]).with_extremes(
                bad="#ffffff"
            )
            f_img = np.where(ok_b, fl_b.astype(np.float64), np.nan)
            axes[2].imshow(
                f_img,
                aspect="auto",
                cmap=flag_cmap,
                vmin=-0.5,
                vmax=1.5,
                interpolation="nearest",
                extent=ext,
            )
            src_str = flag_source or "FLAG"
            pct = 100.0 * float((fl_b & ok_b).sum()) / max(int(ok_b.sum()), 1)
            axes[2].set_title(
                f"3. {src_str} mask ({pct:.1f}% flagged)",
                color=INK,
                fontsize=9.5,
                loc="left",
            )
            side[2].legend(
                handles=[
                    Patch(facecolor="#eef2f6", edgecolor=INK_2, label="unflagged"),
                    Patch(facecolor="#c93b2b", label="flagged"),
                ],
                loc="upper left",
                frameon=False,
                fontsize=7.5,
                labelcolor=INK,
            )

            surv_vis = np.where(ok_b & (~fl_b), surv_2d, np.nan)
            im4 = axes[3].imshow(
                surv_vis,
                aspect="auto",
                cmap=cm_vis,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
                extent=ext,
            )
            fig.colorbar(im4, cax=side[3].inset_axes([0.0, 0.0, 0.06, 1.0])).set_label(
                f"surviving asinh(|V| / noise), {plab}", color=INK_2, fontsize=8
            )
            axes[3].set_title(
                "4. Surviving unflagged visibilities (shared color scale)",
                color=INK,
                fontsize=9.5,
                loc="left",
            )

        if spw_arr is not None:
            cuts = np.flatnonzero(np.diff(spw_arr) != 0) + 1
            for ax in axes:
                for cx in cuts:
                    ax.axvline(float(cx), color=INK_2, lw=0.55, ls="--", alpha=0.55)

        for ax in axes:
            ax.set_ylabel(ylabel, fontsize=8.5, color=INK_2)
            ax.tick_params(colors=INK_2, labelsize=7.5)

        tk = np.arange(0, C, max(1, C // 16))
        axes[-1].set_xticks(tk)
        axes[-1].set_xticklabels([f"{freq[k]:.3f}" for k in tk], rotation=45, ha="right")
        axes[-1].set_xlabel("frequency (GHz)", fontsize=8.5, color=INK_2)

        if tag:
            fig.text(
                0.012, 0.008, tag, fontsize=7.5, color=INK_2, ha="left", va="bottom"
            )

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out
    finally:
        plt.close(fig)


__all__ = [
    "plot_baseline_mask_comparison",
    "plot_roundtrip_waterfall",
]
