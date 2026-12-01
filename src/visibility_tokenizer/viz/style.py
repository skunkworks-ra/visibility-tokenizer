"""Shared publication plot style for visibility-tokenizer v3.

Never imports ``casatools`` or ``aoflagger``; matplotlib is imported lazily
with the headless ``Agg`` backend.
"""

from __future__ import annotations

import textwrap
from typing import Any

import numpy as np

SURFACE = "#fcfcfb"
INK = "#31302b"
INK_2 = "#5c5b52"
GRID = "#e6e5df"

METHOD_COLORS: dict[str, str] = {
    "none": "#9c9a92",
    "tfcrop": "#c07a30",
    "rflag": "#8e3d6b",
    "aoflagger": "#2e8b57",
    "vistok": "#3d6b8e",
    "clusters": "#3d6b8e",
}

FALLBACK_CURVE_COLORS: tuple[str, ...] = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#7b5ea7",
)

WATERFALL_PALETTE: tuple[str, ...] = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#7b5ea7",
    "#b05a2c",
)

DISPLAY_NAMES: dict[str, str] = {
    "none": "unflagged",
    "tfcrop": "tfcrop",
    "rflag": "tfcrop + rflag",
    "aoflagger": "AOFlagger",
    "vistok": "vistok",
    "clusters": "vistok",
}


def get_matplotlib() -> tuple[Any, Any, Any, Any]:
    """Lazily import matplotlib with the Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    return matplotlib, plt, ListedColormap, Patch


def style_axis(ax: Any) -> None:
    """Apply shared minimalist publication styling to a Matplotlib Axes."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def method_color(key: str, fallback_idx: int = 0) -> str:
    """Return a consistent color hex string for a flagging method label."""
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    return FALLBACK_CURVE_COLORS[fallback_idx % len(FALLBACK_CURVE_COLORS)]


def display_name(key: str) -> str:
    """Return a clean human-readable display name for a flagging method label."""
    return DISPLAY_NAMES.get(key, key)


def place_header(
    fig: Any,
    title: str,
    subtitle: str,
    fig_width: float,
    fig_height: float,
    *,
    title_fs: float = 12.0,
    subtitle_fs: float = 8.5,
) -> float:
    """Place wrapped title and subtitle at top of figure and return top rect."""
    y_cursor = 0.985
    title_cols = max(40, int(fig_width * 9.0))
    sub_cols = max(55, int(fig_width * 13.0))

    if title:
        wrapped_title = textwrap.fill(title.strip(), width=title_cols)
        n_lines = wrapped_title.count("\n") + 1
        fig.text(
            0.012,
            y_cursor,
            wrapped_title,
            fontsize=title_fs,
            fontweight="semibold",
            color=INK,
            ha="left",
            va="top",
        )
        y_cursor -= (n_lines * title_fs * 1.32) / (fig_height * 72.0) + 0.008

    if subtitle:
        wrapped_sub = textwrap.fill(subtitle.strip(), width=sub_cols)
        n_lines = wrapped_sub.count("\n") + 1
        fig.text(
            0.012,
            y_cursor,
            wrapped_sub,
            fontsize=subtitle_fs,
            color=INK_2,
            ha="left",
            va="top",
        )
        y_cursor -= (n_lines * subtitle_fs * 1.35) / (fig_height * 72.0) + 0.012

    return float(np.clip(y_cursor - 0.01, 0.70, 0.96))


__all__ = [
    "DISPLAY_NAMES",
    "FALLBACK_CURVE_COLORS",
    "GRID",
    "INK",
    "INK_2",
    "METHOD_COLORS",
    "SURFACE",
    "WATERFALL_PALETTE",
    "display_name",
    "get_matplotlib",
    "method_color",
    "place_header",
    "style_axis",
]
