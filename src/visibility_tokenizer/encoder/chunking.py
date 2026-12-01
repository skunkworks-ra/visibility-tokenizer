"""Pure-NumPy reversible SPW channel chunking (100% CASA-free).

Splits arbitrary-width SPWs (e.g., MeerKAT 1,920 ch, uGMRT 2,048 ch, or
non-divisible channel counts) into contiguous slices of <= ``chunk_size``
channels and stitches chunked boolean masks back to ``(nrow, npol, nchan)``
with exact index fidelity (including descending ``chan_freq`` and arbitrary
chunk presentation order).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VisChunk:
    """One contiguous channel chunk of a parent SPW visibility array."""

    chunk_idx: int
    chan_slice: slice
    vis: np.ndarray  # (nrow, npol, chunk_nchan)
    chan_freq: np.ndarray | None  # (chunk_nchan,) float64 or None
    parent_nchan: int
    descending: bool


def chunk_spw_slices(nchan: int, chunk_size: int = 128) -> list[slice]:
    """Partition ``0..nchan`` into contiguous non-overlapping channel slices of
    length ``<= chunk_size`` (the final tail chunk may be shorter when ``nchan``
    is not divisible by ``chunk_size``)."""
    if isinstance(nchan, bool) or not isinstance(nchan, (int, np.integer)):
        raise TypeError(f"nchan must be an int, got {type(nchan).__name__}")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)):
        raise TypeError(f"chunk_size must be an int, got {type(chunk_size).__name__}")
    n = int(nchan)
    cs = int(chunk_size)
    if n < 1:
        raise ValueError(f"nchan must be >= 1, got {n}")
    if cs < 1:
        raise ValueError(f"chunk_size must be >= 1, got {cs}")
    return [slice(start, min(start + cs, n)) for start in range(0, n, cs)]


def is_descending_freq(cf: np.ndarray) -> bool:
    """Return True if 1D ``cf`` is strictly decreasing, False if strictly
    increasing (or length <= 1). Raises ``ValueError`` on duplicate or
    non-monotonic channel frequencies."""
    cf_arr = np.asarray(cf, dtype=np.float64).ravel()
    if cf_arr.size <= 1:
        return False
    d = np.diff(cf_arr)
    if np.all(d > 0):
        return False
    if np.all(d < 0):
        return True
    raise ValueError(
        "chan_freq must be strictly monotonic (ascending or descending); "
        "got non-monotonic or duplicate channel frequencies"
    )


def chunk_vis(
    vis: np.ndarray,
    chan_freq: np.ndarray | None = None,
    chunk_size: int = 128,
) -> list[VisChunk]:
    """Split a ``(nrow, npol, nchan)`` visibility array (and optional 1D
    ``chan_freq``) into contiguous :class:`VisChunk` slices of ``<= chunk_size``
    channels.

    Channel index order is strictly preserved regardless of whether ``chan_freq``
    is ascending or descending; each :class:`VisChunk` records its exact
    ``chan_slice`` in the parent SPW and a ``descending`` flag so downstream
    consumers and :func:`unchunk_mask` reconstruct the parent channel axis with
    100% index fidelity.
    """
    vis_arr = np.asarray(vis)
    if vis_arr.ndim != 3:
        raise ValueError(
            f"vis must be 3D (nrow, npol, nchan), got shape {vis_arr.shape}"
        )
    nchan = int(vis_arr.shape[2])
    slices = chunk_spw_slices(nchan, chunk_size=chunk_size)

    cf_arr: np.ndarray | None = None
    descending = False
    if chan_freq is not None:
        cf_arr = np.asarray(chan_freq, dtype=np.float64)
        if cf_arr.ndim != 1 or cf_arr.shape[0] != nchan:
            raise ValueError(
                f"chan_freq must be 1D of length {nchan}, got shape {cf_arr.shape}"
            )
        descending = is_descending_freq(cf_arr)

    return [
        VisChunk(
            chunk_idx=idx,
            chan_slice=sl,
            vis=vis_arr[:, :, sl],
            chan_freq=None if cf_arr is None else cf_arr[sl],
            parent_nchan=nchan,
            descending=descending,
        )
        for idx, sl in enumerate(slices)
    ]


def unchunk_mask(
    chunk_masks: Sequence[np.ndarray],
    slices: Sequence[slice],
    nchan: int | None = None,
) -> np.ndarray:
    """Stitch chunked boolean masks back to ``(nrow, npol, nchan)`` using each
    chunk's explicit ``chan_slice``.

    Order-independent: chunks may be supplied in any order (for example,
    reordered by ascending frequency on a descending-``chan_freq`` SPW) and each
    chunk is placed back at its exact original channel indices. Validates that
    ``slices`` form an exact, non-overlapping, gap-free partition of
    ``[0, nchan)``.
    """
    if len(chunk_masks) != len(slices):
        raise ValueError(
            f"chunk_masks length ({len(chunk_masks)}) != slices length ({len(slices)})"
        )
    if len(slices) == 0:
        raise ValueError("chunk_masks and slices must be non-empty")

    norm_slices: list[slice] = []
    for i, sl in enumerate(slices):
        if not isinstance(sl, slice):
            raise TypeError(f"slices[{i}] must be a slice, got {type(sl).__name__}")
        if sl.step not in (None, 1):
            raise ValueError(f"slices[{i}] must have step None or 1, got {sl.step}")
        if sl.start is None or sl.stop is None:
            raise ValueError(f"slices[{i}] must have explicit start and stop, got {sl}")
        start, stop = int(sl.start), int(sl.stop)
        if start < 0 or stop <= start:
            raise ValueError(f"slices[{i}] must satisfy 0 <= start < stop, got {sl}")
        norm_slices.append(slice(start, stop))

    total_nchan = max(sl.stop for sl in norm_slices) if nchan is None else int(nchan)
    if total_nchan < 1:
        raise ValueError(f"nchan must be >= 1, got {total_nchan}")

    covered = np.zeros(total_nchan, dtype=bool)
    nrow: int | None = None
    npol: int | None = None
    validated_masks: list[np.ndarray] = []

    for i, (m_raw, sl) in enumerate(zip(chunk_masks, norm_slices)):
        if sl.stop > total_nchan:
            raise ValueError(
                f"slices[{i}]={sl} exceeds total nchan={total_nchan}"
            )
        if covered[sl].any():
            raise ValueError(f"slices[{i}]={sl} overlaps an earlier slice")
        covered[sl] = True

        m = np.asarray(m_raw)
        if m.ndim != 3:
            raise ValueError(
                f"chunk_masks[{i}] must be 3D (nrow, npol, chunk_nchan), got shape {m.shape}"
            )
        if m.dtype != np.bool_:
            raise TypeError(
                f"chunk_masks[{i}] must have bool dtype, got {m.dtype}"
            )
        expected_c = sl.stop - sl.start
        if m.shape[2] != expected_c:
            raise ValueError(
                f"chunk_masks[{i}] has {m.shape[2]} channels vs slice {sl} ({expected_c})"
            )
        if nrow is None:
            nrow, npol = int(m.shape[0]), int(m.shape[1])
        elif (int(m.shape[0]), int(m.shape[1])) != (nrow, npol):
            raise ValueError(
                f"chunk_masks[{i}] has (nrow, npol)=({m.shape[0]}, {m.shape[1]}) "
                f"vs expected ({nrow}, {npol})"
            )
        validated_masks.append(m)

    if not covered.all():
        missing = np.flatnonzero(~covered)
        raise ValueError(
            f"slices do not cover all {total_nchan} channels "
            f"(first uncovered channel: {int(missing[0])})"
        )

    assert nrow is not None and npol is not None
    out = np.empty((nrow, npol, total_nchan), dtype=bool)
    for m, sl in zip(validated_masks, norm_slices):
        out[:, :, sl] = m
    return out


__all__ = [
    "VisChunk",
    "chunk_spw_slices",
    "chunk_vis",
    "is_descending_freq",
    "unchunk_mask",
]
