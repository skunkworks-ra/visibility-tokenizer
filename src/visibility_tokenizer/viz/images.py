"""Multi-panel continuum and rescued-band image comparison plots.

Pure NumPy + Matplotlib (never imports ``casatools`` or ``aoflagger``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import ImageStats, RescuedReport
from visibility_tokenizer.eval.target import PANELS

from .style import (
    GRID,
    INK,
    INK_2,
    SURFACE,
    display_name,
    get_matplotlib,
    place_header,
)


def _stat_get(stat: ImageStats | Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    if stat is None:
        return default
    if isinstance(stat, Mapping):
        return stat.get(key, default)
    return getattr(stat, key, default)


def _is_ok(stat: ImageStats | Mapping[str, Any] | None) -> bool:
    if stat is None:
        return False
    if isinstance(stat, Mapping):
        if "ok" in stat:
            return bool(stat["ok"])
        return stat.get("status") == "ok"
    return bool(stat.ok)


def plot_continuum_comparison(
    out_path: str | Path,
    maps: Mapping[str, tuple[np.ndarray, np.ndarray] | None],
    stats: Mapping[str, ImageStats | Mapping[str, Any]],
    *,
    labels: Sequence[str] | None = None,
    pre_flag_pct: Mapping[str, float] | None = None,
    post_flag_pct: Mapping[str, float] | None = None,
    cell_arcsec: float | None = None,
    imsize: int | None = None,
    title: str = "",
    subtitle: str = "",
    tag: str = "",
    dpi: int = 170,
    paper: bool = True,
) -> Path:
    """Render a 2 x N continuum comparison figure (top: restored arcsinh, bottom: residual).

    ``paper=True`` (default): column names only; no header, stats text or tag.
    """
    _, plt, _, _ = get_matplotlib()
    from matplotlib.patches import Ellipse

    ordered_labels = list(labels) if labels is not None else list(maps.keys())
    if not ordered_labels:
        raise ValueError("At least one label is required")

    valid_peaks: list[float] = []
    valid_rms: list[float] = []
    inferred_cell = cell_arcsec
    inferred_imsize = imsize

    for lbl in ordered_labels:
        st = stats.get(lbl)
        if not _is_ok(st):
            continue
        pk = _stat_get(st, "peak_jy_beam")
        rms = _stat_get(st, "off_source_rms_jy_beam")
        if rms is None:
            rms = _stat_get(st, "residual_rms_jy_beam")
        if pk is not None and math.isfinite(float(pk)) and float(pk) > 0:
            valid_peaks.append(float(pk))
        if rms is not None and math.isfinite(float(rms)) and float(rms) > 0:
            valid_rms.append(float(rms))
        if inferred_cell is None:
            c = _stat_get(st, "cell_arcsec")
            if c is not None:
                inferred_cell = float(c)
        if inferred_imsize is None:
            im = _stat_get(st, "imsize")
            if im is not None:
                inferred_imsize = int(im)

    if inferred_imsize is None:
        for pair in maps.values():
            if pair is not None:
                inferred_imsize = int(pair[0].shape[0])
                break
        if inferred_imsize is None:
            inferred_imsize = 256
    if inferred_cell is None:
        inferred_cell = 1.0

    half_ext = 0.5 * inferred_imsize * inferred_cell
    extent = [half_ext, -half_ext, -half_ext, half_ext]

    peak_ref = max(valid_peaks) if valid_peaks else 1.0
    rms_ref = min(valid_rms) if valid_rms else 1e-3
    asinh_scale = max(rms_ref * 3.0, peak_ref * 1e-4)
    vmax_asinh = math.asinh(peak_ref / asinh_scale)
    vmin_asinh = -math.asinh(min(peak_ref * 0.05, 10.0 * asinh_scale) / asinh_scale)
    res_lim_mjy = 5.0 * (float(np.median(valid_rms)) if valid_rms else rms_ref) * 1e3

    ncols = len(ordered_labels)
    fig_w = max(7.0, 3.4 * ncols)
    fig_h = 6.9
    fig, axes = plt.subplots(
        2, ncols, figsize=(fig_w, fig_h), sharex=True, sharey=True, squeeze=False
    )
    fig.patch.set_facecolor(SURFACE)
    try:
        im_top = im_bot = None
        for col, lbl in enumerate(ordered_labels):
            ax_i = axes[0, col]
            ax_r = axes[1, col]
            for ax in (ax_i, ax_r):
                ax.set_facecolor("#eae9e4")
                for sp in ax.spines.values():
                    sp.set_color(GRID)
                ax.tick_params(colors=INK_2, labelsize=7.5)

            st = stats.get(lbl)
            pair = maps.get(lbl)
            flag_str = ""
            if pre_flag_pct is not None and lbl in pre_flag_pct:
                p_pre = float(pre_flag_pct[lbl])
                if post_flag_pct is not None and lbl in post_flag_pct:
                    flag_str = f"flag {p_pre:.1f}% -> {float(post_flag_pct[lbl]):.1f}%"
                else:
                    flag_str = f"flag {p_pre:.1f}%"

            if pair is None or not _is_ok(st):
                err = _stat_get(st, "error") or "NO IMAGE"
                for ax, msg in ((ax_i, str(err)[:36]), (ax_r, "NO RESIDUAL")):
                    ax.text(
                        0.5,
                        0.5,
                        msg,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color=INK_2,
                    )
                    ax.set_xlim(half_ext, -half_ext)
                    ax.set_ylim(-half_ext, half_ext)
                ax_i.set_title(
                    f"{display_name(lbl)}\n{flag_str}".strip(),
                    fontsize=9.2,
                    color=INK,
                )
                continue

            img, res = pair
            im_top = ax_i.imshow(
                np.arcsinh(img / asinh_scale),
                origin="lower",
                extent=extent,
                vmin=vmin_asinh,
                vmax=vmax_asinh,
                cmap="magma",
            )
            im_bot = ax_r.imshow(
                res * 1e3,
                origin="lower",
                extent=extent,
                vmin=-res_lim_mjy,
                vmax=res_lim_mjy,
                cmap="RdBu_r",
            )

            bmaj = _stat_get(st, "beam_major_arcsec")
            bmin = _stat_get(st, "beam_minor_arcsec")
            if bmaj is not None and bmin is not None:
                ell = Ellipse(
                    (half_ext * 0.78, -half_ext * 0.78),
                    width=float(bmin),
                    height=float(bmaj),
                    angle=0.0,
                    edgecolor="#ffffff",
                    facecolor="none",
                    lw=1.0,
                )
                ax_i.add_patch(ell)

            pk = _stat_get(st, "peak_jy_beam")
            rms = _stat_get(st, "off_source_rms_jy_beam")
            if rms is None:
                rms = _stat_get(st, "residual_rms_jy_beam")
            dr = _stat_get(st, "dynamic_range")
            if dr is None:
                dr = _stat_get(st, "dynamic_range_residual")

            top_parts = [flag_str] if flag_str else []
            if pk is not None and math.isfinite(float(pk)):
                top_parts.append(f"pk {float(pk):.2f} Jy/bm")
            if paper:
                ax_i.set_title(display_name(lbl), fontsize=9.0, color=INK)
                continue
            ax_i.set_title(
                f"{display_name(lbl)}\n" + " | ".join(top_parts),
                fontsize=9.0,
                color=INK,
            )
            bot_parts: list[str] = []
            if rms is not None and math.isfinite(float(rms)):
                bot_parts.append(f"RMS {float(rms) * 1e3:.2f} mJy/bm")
            if dr is not None and math.isfinite(float(dr)):
                bot_parts.append(f"DR {float(dr):,.0f}")
            ax_r.set_title(" | ".join(bot_parts), fontsize=8.5, color=INK_2)

        axes[0, 0].set_ylabel(
            "Dec offset (arcsec)\nRestored (arcsinh)", fontsize=8.5, color=INK_2
        )
        axes[1, 0].set_ylabel(
            "Dec offset (arcsec)\nResidual (mJy/bm)", fontsize=8.5, color=INK_2
        )
        for col in range(ncols):
            axes[1, col].set_xlabel("RA offset (arcsec)", fontsize=8.5, color=INK_2)

        sub_text = subtitle or (
            f"Shared scales across columns (asinh scale={asinh_scale * 1e3:.2f} mJy/bm, "
            f"residual +/-{res_lim_mjy:.1f} mJy/bm)."
        )
        top_rect = 0.99 if paper else place_header(
            fig,
            title or "Continuum imaging comparison",
            sub_text,
            fig_w,
            fig_h,
            title_fs=12.0,
            subtitle_fs=8.2,
        )
        if tag and not paper:
            fig.text(
                0.012, 0.008, tag, fontsize=7.5, color=INK_2, ha="left", va="bottom"
            )

        fig.tight_layout(rect=[0.0, 0.0 if paper else 0.02, 0.915, top_rect if paper else min(top_rect, 0.91)])
        if im_top is not None:
            cax1 = fig.add_axes([0.925, 0.51, 0.013, 0.35])
            cb1 = fig.colorbar(im_top, cax=cax1)
            cb1.set_label("arcsinh(I / s0)", fontsize=8, color=INK_2)
            cb1.ax.tick_params(labelsize=7, colors=INK_2)
        if im_bot is not None:
            cax2 = fig.add_axes([0.925, 0.08, 0.013, 0.35])
            cb2 = fig.colorbar(im_bot, cax=cax2)
            cb2.set_label("mJy / beam", fontsize=8, color=INK_2)
            cb2.ax.tick_params(labelsize=7, colors=INK_2)

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, facecolor=SURFACE)
        return out
    finally:
        plt.close(fig)


def plot_rescued_band_comparison(
    out_path: str | Path,
    report: RescuedReport,
    maps: Mapping[str, tuple[np.ndarray, np.ndarray] | None],
    *,
    tag: str = "",
    dpi: int = 170,
    paper: bool = True,
) -> Path:
    """Render a 2 x 4 rescued-band imaging comparison figure from a ``RescuedReport``.

    Expected keys in ``maps``:
      ``"shared_clean"``, ``"rescued_only"``, ``"vistok_full"``, ``"comparator_full"``.
    """
    panel_order = ("shared_clean", "rescued_only", "vistok_full", "comparator_full")
    panel_titles = {
        "shared_clean": "Shared-clean band",
        "rescued_only": "Rescued-only band",
        "vistok_full": "vistok full band",
        "comparator_full": f"{display_name(report.comparator)} full band",
    }
    stats_map: dict[str, ImageStats | None] = {
        "shared_clean": report.shared_clean_image,
        "rescued_only": report.rescued_only_image,
        "vistok_full": report.vistok_full_image,
        "comparator_full": report.comparator_full_image,
    }
    remapped_maps = {panel_titles[k]: maps.get(k) for k in panel_order}
    remapped_stats = {
        panel_titles[k]: stats_map[k] for k in panel_order if stats_map[k] is not None
    }

    sub_parts = [
        f"rescued pixels: {report.rescued_pixel_pct:.2f}% ({report.rescued_pixel_count:,}/{report.total_pixel_count:,})"
    ]
    if report.rescued_survival_pct is not None:
        sub_parts.append(f"cal survival: {report.rescued_survival_pct:.1f}%")
    if report.rescued_ratio_median is not None:
        sub_parts.append(f"rescued |C|/|M| med={report.rescued_ratio_median:.4f}")
    if report.rms_reduction_pct is not None:
        # rms_reduction_pct > 0 means vistok RMS is lower than the comparator's.
        sub_parts.append(f"vistok RMS vs {report.comparator}={-report.rms_reduction_pct:+.1f}%")
    if report.dr_gain_ratio is not None:
        sub_parts.append(f"DR ratio={report.dr_gain_ratio:.2f}x")
    if (
        report.bp_smoothness_rescued_rms is not None
        and report.bp_smoothness_shared_rms is not None
    ):
        sub_parts.append(
            f"B(nu) smooth RMS rescued={report.bp_smoothness_rescued_rms:.4f} "
            f"vs shared={report.bp_smoothness_shared_rms:.4f}"
        )

    return plot_continuum_comparison(
        out_path,
        maps=remapped_maps,
        stats=remapped_stats,
        labels=[panel_titles[k] for k in panel_order],
        title=(
            f"Rescued-band imaging: {report.dataset} ({report.field_name}) "
            f"-- vistok vs {display_name(report.comparator)}"
        ),
        subtitle=" | ".join(sub_parts),
        tag=tag or "vistok rescue-image",
        dpi=dpi,
        paper=paper,
    )


def plot_target_compare(out_path: Path, report: dict, maps: dict) -> Path:
    return plot_continuum_comparison(
        out_path,
        maps={t: maps.get(k) for k, t in PANELS},
        stats={t: report["images"][k] for k, t in PANELS if k in report["images"]},
        labels=[t for _, t in PANELS],
    )


__all__ = [
    "plot_target_compare",
    "plot_continuum_comparison",
    "plot_rescued_band_comparison",
]
