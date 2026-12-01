"""Calibrated and pre/post-flagging spectrum comparison plots.

Pure NumPy + Matplotlib (never imports ``casatools`` or ``aoflagger``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .style import (
    GRID,
    INK,
    INK_2,
    SURFACE,
    display_name,
    get_matplotlib,
    method_color,
    place_header,
    style_axis,
)


def _positive_finite(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float64)
    return np.where(np.isfinite(v) & (v > 0.0), v, np.nan)


def _curve_label(
    key: str,
    flag_fracs: Mapping[str, float],
    post_flag_fracs: Mapping[str, float] | None,
) -> str:
    disp = display_name(key)
    if key not in flag_fracs:
        return disp
    pre_pct = 100.0 * float(flag_fracs[key])
    if post_flag_fracs is not None and key in post_flag_fracs:
        post_pct = 100.0 * float(post_flag_fracs[key])
        return f"{disp} ({pre_pct:.1f}% -> {post_pct:.1f}%)"
    return f"{disp} ({pre_pct:.1f}% flagged)"


def compute_spw_edge_mask(
    spw_nchan: Sequence[int],
    trim_edge: int | None = None,
    edge_trim_frac: float = 0.05,
) -> np.ndarray:
    """Return boolean edge mask across concatenated channels using per-SPW nchan."""
    parts: list[np.ndarray] = []
    for n in spw_nchan:
        n_int = int(n)
        if n_int <= 0:
            continue
        k = (
            int(trim_edge)
            if trim_edge is not None
            else int(round(float(edge_trim_frac) * n_int))
        )
        m = np.zeros(n_int, dtype=bool)
        if k > 0 and 2 * k < n_int:
            m[:k] = True
            m[-k:] = True
        parts.append(m)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def plot_calibrated_spectrum(
    out_path: str | Path,
    freq_ghz: np.ndarray,
    curves: Mapping[str, np.ndarray],
    flag_fracs: Mapping[str, float],
    post_flag_fracs: Mapping[str, float] | None = None,
    model: np.ndarray | None = None,
    spw_bounds: Sequence[float] | np.ndarray | None = None,
    *,
    shade_key: str | None = "vistok",
    edge_mask: np.ndarray | None = None,
    title: str = "",
    subtitle: str = "",
    tag: str = "",
    ratio_ylim: tuple[float, float] | None = None,
    dpi: int = 160,
    paper: bool = True,
) -> Path:
    """Plot calibrated median ``|CORRECTED|`` spectrum and ``|CORRECTED| / |MODEL|`` ratio.

    Includes optional ``100%``-flagged channel shading for ``shade_key``
    (non-edge channels that are NaN in ``curves[shade_key]``).
    """
    _, plt, _, _ = get_matplotlib()

    f = np.asarray(freq_ghz, dtype=np.float64)
    if f.ndim != 1 or f.size == 0:
        raise ValueError(f"freq_ghz must be a non-empty 1D array, got shape {f.shape}")
    order = np.argsort(f)
    f_ord = f[order]

    edge_ord = (
        np.asarray(edge_mask, dtype=bool)[order]
        if edge_mask is not None
        else np.zeros(f.size, dtype=bool)
    )

    has_model = model is not None
    model_ord = (
        _positive_finite(np.asarray(model, dtype=np.float64)[order])
        if has_model
        else None
    )

    fig_w = 10.6
    fig_h = 6.8 if has_model else 4.8
    if has_model:
        fig, (ax_top, ax_bot) = plt.subplots(
            2,
            1,
            figsize=(fig_w, fig_h),
            sharex=True,
            gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.14},
            facecolor=SURFACE,
        )
        axes = (ax_top, ax_bot)
    else:
        fig, ax_top = plt.subplots(1, 1, figsize=(fig_w, fig_h), facecolor=SURFACE)
        ax_bot = None
        axes = (ax_top,)

    try:
        for ax in axes:
            style_axis(ax)

        if spw_bounds is not None:
            for b in np.asarray(spw_bounds, dtype=np.float64).ravel():
                if np.isfinite(b):
                    for ax in axes:
                        ax.axvline(
                            float(b), color=INK_2, lw=0.55, ls=":", alpha=0.42, zorder=1
                        )

        # Shade non-edge channels completely removed (100% flagged -> NaN)
        eff_shade_key = shade_key
        if eff_shade_key not in curves and "clusters" in curves:
            eff_shade_key = "clusters"
        if eff_shade_key is not None and eff_shade_key in curves:
            sh_raw = np.asarray(curves[eff_shade_key], dtype=np.float64)[order]
            fully_flagged = (~edge_ord) & (~np.isfinite(sh_raw))
            if fully_flagged.any():
                idx = np.flatnonzero(fully_flagged)
                runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
                df = float(np.median(np.diff(f_ord))) if f_ord.size > 1 else 0.0
                sh_color = method_color(eff_shade_key)
                sh_label = f"{display_name(eff_shade_key)}: 100% flagged"
                for ri, rn in enumerate(runs):
                    for ax_i, ax in enumerate(axes):
                        ax.axvspan(
                            f_ord[rn[0]] - 0.5 * df,
                            f_ord[rn[-1]] + 0.5 * df,
                            color=sh_color,
                            alpha=0.14,
                            lw=0,
                            zorder=0,
                            label=sh_label if (ri == 0 and ax_i == 0) else None,
                        )

        all_pos: list[np.ndarray] = []
        all_ratios: list[np.ndarray] = []
        fallback_idx = 0

        for key, raw_vals in curves.items():
            arr = np.asarray(raw_vals, dtype=np.float64)
            if arr.shape != f.shape:
                raise ValueError(
                    f"curve {key!r} has shape {arr.shape}, expected {f.shape}"
                )
            v_ord = _positive_finite(arr[order])
            if edge_mask is not None:
                v_ord = np.where(edge_ord, np.nan, v_ord)
            color = method_color(key, fallback_idx)
            fallback_idx += 1

            is_primary = key in ("vistok", "clusters")
            lw = 1.45 if is_primary else 1.25
            zorder = 4 if is_primary else 3
            label = display_name(key) if paper else _curve_label(key, flag_fracs, post_flag_fracs)
            ax_top.plot(f_ord, v_ord, color=color, lw=lw, zorder=zorder, label=label)

            fin = v_ord[np.isfinite(v_ord)]
            if fin.size:
                all_pos.append(fin)

            if ax_bot is not None and model_ord is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(
                        np.isfinite(v_ord) & np.isfinite(model_ord),
                        v_ord / model_ord,
                        np.nan,
                    )
                ax_bot.plot(f_ord, ratio, color=color, lw=lw, zorder=zorder)
                rfin = ratio[np.isfinite(ratio)]
                if rfin.size:
                    all_ratios.append(rfin)

        if model_ord is not None:
            m_plot = np.where(edge_ord, np.nan, model_ord) if edge_mask is not None else model_ord
            ax_top.plot(
                f_ord,
                m_plot,
                color=INK,
                lw=1.1,
                ls="--",
                zorder=5,
                label="model" if paper else "setjy model",
            )
            mfin = m_plot[np.isfinite(m_plot)]
            if mfin.size:
                all_pos.append(mfin)

        if all_pos:
            cat_pos = np.concatenate(all_pos)
            ax_top.set_yscale("log")
            lo = float(np.min(cat_pos))
            hi = float(np.max(cat_pos))
            if hi <= lo:
                ax_top.set_ylim(lo * 0.5, hi * 2.0)
            else:
                ax_top.set_ylim(lo * 0.82, hi * 1.35)

        ax_top.tick_params(axis="y", which="minor", labelsize=8, labelcolor=INK_2)
        ax_top.set_ylabel("median |CORRECTED| (Jy)", fontsize=9, color=INK_2)
        if not paper:
            ax_top.set_title(
                "Calibrated spectrum (log scale)", fontsize=10, color=INK, loc="left"
            )
        handles, labels = ax_top.get_legend_handles_labels()
        if handles:
            ncol = 2 if len(handles) >= 4 else 1
            ax_top.legend(
                handles,
                labels,
                frameon=True,
                facecolor=SURFACE,
                edgecolor=GRID,
                framealpha=0.92,
                fontsize=8,
                labelcolor=INK,
                loc="upper right",
                ncol=ncol,
            )

        if ax_bot is not None:
            ax_bot.axhline(1.0, color=INK, lw=0.9, ls="--", alpha=0.75, zorder=2)
            clipped_note = ""
            cat_r = (
                np.concatenate(all_ratios)
                if all_ratios
                else np.array([], dtype=np.float64)
            )
            if ratio_ylim is not None:
                ymin, ymax = ratio_ylim
            elif cat_r.size:
                p1, p98 = np.percentile(cat_r, [1.0, 98.0])
                ymin = min(0.85, max(0.0, float(p1) - 0.05))
                ymax = min(max(1.25, float(p98) * 1.12), 2.5)
            else:
                ymin, ymax = 0.8, 1.2
            if cat_r.size:
                rmin = float(np.min(cat_r))
                rmax = float(np.max(cat_r))
                clip_parts: list[str] = []
                if rmin < ymin:
                    clip_parts.append(f"dips down to {rmin:.2f}x")
                if rmax > ymax:
                    clip_parts.append(f"peaks up to {rmax:.1f}x")
                if clip_parts:
                    clipped_note = f"  ({'; '.join(clip_parts)} clipped; see log panel)"
            ax_bot.set_ylim(ymin, ymax)
            ax_bot.set_ylabel("|CORRECTED| / |MODEL|", fontsize=9, color=INK_2)
            if not paper:
                ax_bot.set_title(
                    f"Model ratio (linear around 1.0){clipped_note}",
                    fontsize=10,
                    color=INK,
                    loc="left",
                )
            ax_bot.set_xlabel("frequency (GHz)", fontsize=9, color=INK_2)
        else:
            ax_top.set_xlabel("frequency (GHz)", fontsize=9, color=INK_2)

        if paper:
            top_rect = 1.0
            tag = ""
        else:
            top_rect = place_header(
                fig,
                title or "Calibrated spectrum after flagging and calibration",
                subtitle,
                fig_w,
                fig_h,
            )
        bottom_rect = 0.035 if tag else 0.015
        if tag:
            fig.text(
                0.012, 0.008, tag, fontsize=7.5, color=INK_2, ha="left", va="bottom"
            )

        fig.subplots_adjust(
            left=0.085,
            right=0.985,
            top=top_rect - 0.025,
            bottom=bottom_rect + 0.065,
        )
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out
    finally:
        plt.close(fig)


def plot_per_antenna_spectra(
    out_path: str | Path,
    freq_ghz: np.ndarray,
    ant_names: Sequence[str],
    per_ant_curves: Mapping[str, Mapping[str, np.ndarray]],
    flag_fracs: Mapping[str, float],
    *,
    edge_mask: np.ndarray | None = None,
    title: str = "",
    subtitle: str = "",
    tag: str = "",
    dpi: int = 150,
) -> Path:
    """Plot a shared-y-axis per-antenna grid of calibrated spectra.

    Parameters
    ----------
    per_ant_curves:
        Mapping ``method_label -> {ant_name -> 1D amplitude array}``.
    """
    _, plt, _, _ = get_matplotlib()

    f = np.asarray(freq_ghz, dtype=np.float64)
    order = np.argsort(f)
    f_ord = f[order]
    edge_ord = (
        np.asarray(edge_mask, dtype=bool)[order]
        if edge_mask is not None
        else np.zeros(f.size, dtype=bool)
    )

    n = len(ant_names)
    if n == 0:
        raise ValueError("ant_names must be non-empty")
    ncol = int(np.ceil(np.sqrt(n)))
    nrow = int(np.ceil(n / ncol))

    methods = list(per_ant_curves.keys())
    finite_parts: list[np.ndarray] = []
    for k in methods:
        for a in ant_names:
            if a in per_ant_curves[k]:
                v = _positive_finite(np.asarray(per_ant_curves[k][a])[order])
                if edge_mask is not None:
                    v = np.where(edge_ord, np.nan, v)
                fin = v[np.isfinite(v)]
                if fin.size:
                    finite_parts.append(fin)

    if finite_parts:
        all_fin = np.concatenate(finite_parts)
        lo, hi = np.percentile(all_fin, [0.5, 99.9])
        lo = max(float(lo) * 0.7, 1e-12)
        hi = max(float(hi) * 1.4, lo * 2.0)
    else:
        lo, hi = 1e-3, 1.0

    fig_w = 3.0 * ncol
    fig_h = 2.3 * nrow + 1.0
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(fig_w, fig_h),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.patch.set_facecolor(SURFACE)
    try:
        for i, ax in enumerate(axes.ravel()):
            if i >= n:
                ax.set_visible(False)
                continue
            a = ant_names[i]
            style_axis(ax)
            for m_idx, k in enumerate(methods):
                if a not in per_ant_curves[k]:
                    continue
                v = _positive_finite(np.asarray(per_ant_curves[k][a])[order])
                if edge_mask is not None:
                    v = np.where(edge_ord, np.nan, v)
                z = 3 if k in ("vistok", "clusters") else 2
                ax.plot(f_ord, v, color=method_color(k, m_idx), lw=1.1, zorder=z)
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.text(
                0.03,
                0.90,
                a,
                transform=ax.transAxes,
                fontsize=9,
                color=INK,
                va="top",
                ha="left",
            )

        handles = [
            plt.Line2D([], [], color=method_color(k, idx), lw=1.2)
            for idx, k in enumerate(methods)
        ]
        labels = [_curve_label(k, flag_fracs, None) for k in methods]
        if handles:
            fig.legend(
                handles,
                labels,
                frameon=False,
                fontsize=9,
                labelcolor=INK,
                ncol=len(handles),
                loc="upper right",
                bbox_to_anchor=(0.995, 0.985),
            )
        top_rect = place_header(
            fig,
            title or "Corrected spectrum per antenna",
            subtitle or "Shared log y-axis across panels so antenna differences survive.",
            fig_w,
            fig_h,
            title_fs=12.5,
            subtitle_fs=8.5,
        )
        for ax in axes[-1]:
            if ax.get_visible():
                ax.set_xlabel("frequency (GHz)", fontsize=9, color=INK_2)
        for row in axes:
            row[0].set_ylabel("median amplitude", fontsize=9, color=INK_2)
        if tag:
            fig.text(
                0.012, 0.008, tag, fontsize=7.5, color=INK_2, ha="left", va="bottom"
            )
        fig.tight_layout(rect=[0.0, 0.02, 1.0, min(top_rect, 0.94)])
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out
    finally:
        plt.close(fig)


def plot_spectrum_before_after(
    out_path: str | Path,
    freq_ghz: np.ndarray,
    spw_ids: np.ndarray,
    raw_q: tuple[np.ndarray, np.ndarray, np.ndarray],
    after_q: tuple[np.ndarray, np.ndarray, np.ndarray],
    pre_flag_pct: np.ndarray,
    final_flag_pct: np.ndarray,
    bad_spws: Sequence[int] = (),
    title: str = "",
    tag: str = "",
    *,
    prior_med: np.ndarray | None = None,
    clear_first: bool = False,
    dpi: int = 140,
) -> Path:
    """Plot 3-panel before-vs-after visibility amplitude spectrum across SPWs."""
    _, plt, _, _ = get_matplotlib()

    f_ghz = np.asarray(freq_ghz, dtype=np.float64)
    spw_arr = np.asarray(spw_ids, dtype=np.int64)
    r25, rm, r75 = (np.asarray(x, dtype=np.float64) for x in raw_q)
    a25, am, a75 = (np.asarray(x, dtype=np.float64) for x in after_q)
    p_ch = np.asarray(pre_flag_pct, dtype=np.float64)
    f_ch = np.asarray(final_flag_pct, dtype=np.float64)

    n = f_ghz.size
    if n == 0:
        raise ValueError("freq_ghz must be non-empty")

    x_idx = np.arange(n)
    has_prior = bool(np.any(np.nan_to_num(p_ch, nan=0.0) > 0.0))
    pm_arr = np.asarray(prior_med, dtype=np.float64) if prior_med is not None else None

    fig_w, fig_h = 15.0, 10.6
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(fig_w, fig_h),
        sharex=True,
        gridspec_kw={"height_ratios": [1.22, 1.15, 0.78], "hspace": 0.24},
        facecolor=SURFACE,
    )
    try:
        for ax in axes:
            style_axis(ax)

        r25_p, rm_p, r75_p = _positive_finite(r25), _positive_finite(rm), _positive_finite(r75)
        a25_p, am_p, a75_p = _positive_finite(a25), _positive_finite(am), _positive_finite(a75)

        axes[0].fill_between(x_idx, r25_p, r75_p, color="#eb6834", alpha=0.22, step="mid")
        axes[0].plot(x_idx, rm_p, color="#c93b2b", lw=1.0, label="Raw |DATA| (median & IQR)")
        if pm_arr is not None and has_prior and not clear_first:
            axes[0].plot(
                x_idx,
                _positive_finite(pm_arr),
                color="#6d6c65",
                lw=0.9,
                ls="--",
                label="Input MS ~FLAG median",
            )
        axes[0].fill_between(x_idx, a25_p, a75_p, color="#2a78d6", alpha=0.26, step="mid")
        axes[0].plot(
            x_idx, am_p, color="#1859a9", lw=1.25, label="After flagging (~FLAG median & IQR)"
        )

        pos_vals = np.concatenate(
            [v[np.isfinite(v)] for v in (r25_p, rm_p, r75_p, a25_p, am_p, a75_p) if np.isfinite(v).any()]
            or [np.array([], dtype=np.float64)]
        )
        if pos_vals.size:
            axes[0].set_yscale("log")
            lo_p, hi_p = float(np.min(pos_vals)), float(np.max(pos_vals))
            axes[0].set_ylim(lo_p * 0.5, hi_p * 2.5) if hi_p <= lo_p else axes[0].set_ylim(lo_p * 0.70, hi_p * 2.0)

        axes[0].set_ylabel("|DATA| (log scale)", color=INK_2, fontsize=8.5)
        axes[0].set_title(
            "1. Full-range amplitude spectrum (log y-scale): raw |DATA| vs after flagging",
            color=INK,
            fontsize=9.5,
            loc="left",
        )
        axes[0].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=3, labelcolor=INK)

        axes[1].fill_between(x_idx, r25, r75, color="#eb6834", alpha=0.14, step="mid")
        axes[1].plot(x_idx, rm, color="#c93b2b", lw=0.8, alpha=0.55, label="Raw |DATA| (clipped to zoom)")
        if pm_arr is not None and has_prior and not clear_first:
            axes[1].plot(x_idx, pm_arr, color="#6d6c65", lw=0.85, ls="--", label="Input MS ~FLAG median")
        axes[1].fill_between(x_idx, a25, a75, color="#2a78d6", alpha=0.28, step="mid")
        axes[1].plot(x_idx, am, color="#1859a9", lw=1.3, label="After flagging (~FLAG continuum)")

        zoom_ref = a75[np.isfinite(a75)]
        if not zoom_ref.size:
            zoom_ref = am[np.isfinite(am)]
        if not zoom_ref.size:
            zoom_ref = r75[np.isfinite(r75)]
        if zoom_ref.size:
            axes[1].set_ylim(0.0, max(float(np.percentile(zoom_ref, 98.0)) * 1.35, 1e-6))

        axes[1].set_ylabel("|DATA| (linear zoom)", color=INK_2, fontsize=8.5)
        axes[1].set_title(
            "2. Continuum zoom (linear scale; surviving RFI spikes stand out here)",
            color=INK,
            fontsize=9.5,
            loc="left",
        )
        axes[1].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=3, labelcolor=INK)

        if clear_first and has_prior:
            axes[2].plot(x_idx, p_ch, color="#8c8b82", lw=0.85, ls=":", label="Input MS flags before --clear-first (%)")
        else:
            axes[2].fill_between(x_idx, 0.0, p_ch, color="#9e9d95", alpha=0.45, step="mid", label="Pre-existing MS flags (%)")
        axes[2].plot(x_idx, f_ch, color="#c93b2b", lw=1.15, label="Final flags (%)")
        axes[2].set_ylim(0.0, 104.0)
        axes[2].set_ylabel("flagged (%)", color=INK_2, fontsize=8.5)
        axes[2].set_title("3. Per-channel flag percentage across frequency", color=INK, fontsize=9.5, loc="left")
        axes[2].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=2, labelcolor=INK)

        cuts = np.flatnonzero(np.diff(spw_arr) != 0) + 1
        bounds = np.r_[0, cuts, n]
        bad_set = {int(s) for s in bad_spws}
        for ax in axes:
            for cx in cuts:
                ax.axvline(int(cx), color=INK_2, lw=0.5, ls="--", alpha=0.45)
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                if int(spw_arr[b0]) in bad_set:
                    ax.axvspan(int(b0), int(b1), color="#c93b2b", alpha=0.07, lw=0)

        xaxis_tf = axes[0].get_xaxis_transform()
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            sid = int(spw_arr[b0])
            axes[0].text(
                0.5 * (int(b0) + int(b1)),
                0.965,
                f"s{sid}",
                transform=xaxis_tf,
                fontsize=7,
                fontweight="bold",
                color="#c93b2b" if sid in bad_set else INK_2,
                ha="center",
                va="top",
            )

        tk = np.arange(0, n, max(1, n // 16))
        axes[2].set_xticks(tk)
        axes[2].set_xticklabels([f"{f_ghz[k]:.3f}" for k in tk], rotation=45, ha="right")
        axes[2].set_xlabel("frequency, GHz (channels in frequency order)", color=INK_2, fontsize=8.5)

        top_rect = place_header(
            fig,
            title or "Visibility amplitude spectrum before vs after flagging",
            "",
            fig_w,
            fig_h,
            title_fs=11.5,
        )
        if tag:
            fig.text(0.012, 0.008, tag, color=INK_2, fontsize=7.5, ha="left", va="bottom")

        fig.subplots_adjust(left=0.065, right=0.985, top=top_rect - 0.025, bottom=0.085)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out
    finally:
        plt.close(fig)


__all__ = [
    "compute_spw_edge_mask",
    "plot_calibrated_spectrum",
    "plot_per_antenna_spectra",
    "plot_spectrum_before_after",
]
