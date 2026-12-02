"""Pure-NumPy delay-invariant regime detection and healthy reference antenna selection.

100% CASA-free, AOFlagger-free, and PyTorch-free.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..contracts import DEFAULT_PHASE_COS_FLOOR, RegimeDecision


def incoherent_only_cluster_ids(clusterer: Mapping[str, Any]) -> tuple[int, ...]:
    """Return sorted cluster IDs whose structured tag set is exactly ``{"incoherent"}``."""
    tags = clusterer.get("tags")
    if isinstance(tags, Mapping):
        return tuple(
            sorted(int(cid) for cid, tset in tags.items() if set(tset) == {"incoherent"})
        )
    # Fallback for legacy clusterer dicts lacking structured tags.
    reasons = clusterer.get("reasons", {})
    return tuple(
        sorted(int(cid) for cid, r in reasons.items() if str(r).strip() == "incoherent")
    )


def antenna_fault_cluster_ids(
    clusterer: Mapping[str, Any],
    effective_good_ids: Sequence[int] = (),
) -> tuple[int, ...]:
    """Return sorted cluster IDs tagged with ``"antenna"`` that are not in ``effective_good_ids``."""
    eff_set = {int(g) for g in effective_good_ids}
    tags = clusterer.get("tags")
    if isinstance(tags, Mapping):
        return tuple(
            sorted(
                int(cid)
                for cid, tset in tags.items()
                if "antenna" in set(tset) and int(cid) not in eff_set
            )
        )
    reasons = clusterer.get("reasons", {})
    return tuple(
        sorted(
            int(cid)
            for cid, r in reasons.items()
            if "antenna " in str(r) and int(cid) not in eff_set
        )
    )


def compute_delay_centered_cos(
    x: np.ndarray,
    ant1: np.ndarray,
    ant2: np.ndarray,
    spw: np.ndarray,
    pol: np.ndarray,
    *,
    ref_mask: np.ndarray | None = None,
    min_group_pixels: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-``(ant1, ant2, spw, pol)`` resultant lengths and delay-centered
    phase deviation ``cos(dphi - angle(u_bar))``.

    Because an uncalibrated linear instrumental delay shifts the adjacent-channel
    phase step by a constant angle ``theta_bar = 2 * pi * tau * df`` across
    channels on each ``(baseline, spw, pol)``, the resultant length
    ``R = |mean(exp(i * dphi))|`` and centered deviation
    ``cos(dphi - theta_bar)`` are strictly invariant to arbitrary linear delays.

    Args:
        x: ``(N, 3)`` array holding ``(amp_feat, cos(dphi), sin(dphi))``.
        ant1, ant2, spw, pol: ``(N,)`` integer metadata arrays.
        ref_mask: Optional ``(N,)`` boolean mask specifying which pixels enter
            the per-group mean phasor ``u_bar``. Defaults to ``x[:, 0] > 0``.
        min_group_pixels: Minimum pixel count in ``ref_mask`` for a group to use
            its own ``theta_bar`` (otherwise falls back to raw ``cos(dphi)``).

    Returns:
        ``(centered_cos, group_resultants, group_counts)`` where:
          - ``centered_cos``: ``(N,)`` float32 in ``[-1, 1]``
          - ``group_resultants``: ``(G,)`` float64 resultant length per group
          - ``group_counts``: ``(G,)`` int64 pixel count in ``ref_mask`` per group
    """
    x_arr = np.asarray(x, dtype=np.float64)
    n = len(x_arr)
    if n == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )

    a1 = np.asarray(ant1, dtype=np.int64)
    a2 = np.asarray(ant2, dtype=np.int64)
    sp = np.asarray(spw, dtype=np.int64)
    pl = np.asarray(pol, dtype=np.int64)
    rmask = (
        (x_arr[:, 0] > 0.0)
        if ref_mask is None
        else np.asarray(ref_mask, dtype=bool)
    )

    lo_a = np.minimum(a1, a2)
    hi_a = np.maximum(a1, a2)
    a_stride = int(max(hi_a.max(initial=0), 0)) + 1
    s_stride = int(max(sp.max(initial=0), 0)) + 1
    p_stride = int(max(pl.max(initial=0), 0)) + 1
    keys = ((lo_a * a_stride + hi_a) * s_stride + sp) * p_stride + pl

    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_groups = len(uniq_keys)

    w = rmask.astype(np.float64)
    counts = np.bincount(inv, weights=w, minlength=n_groups).astype(np.int64)
    sum_c = np.bincount(inv, weights=w * x_arr[:, 1], minlength=n_groups)
    sum_s = np.bincount(inv, weights=w * x_arr[:, 2], minlength=n_groups)

    denom = np.maximum(counts, 1)
    mean_c = sum_c / denom
    mean_s = sum_s / denom
    resultants = np.hypot(mean_c, mean_s)

    valid_g = (counts >= int(min_group_pixels)) & (resultants > 1e-6)
    safe_r = np.where(valid_g, resultants, 1.0)
    uc = np.where(valid_g, mean_c / safe_r, 1.0)
    us = np.where(valid_g, mean_s / safe_r, 0.0)

    centered = x_arr[:, 1] * uc[inv] + x_arr[:, 2] * us[inv]
    centered = np.clip(centered, -1.0, 1.0).astype(np.float32)
    return centered, resultants, counts


def select_ref_ant(
    ant1: np.ndarray,
    ant2: np.ndarray,
    nz: np.ndarray,
    lab: np.ndarray,
    effective_good_ids: Sequence[int],
    *,
    coherent_sky: bool,
    centered_cos: np.ndarray,
    min_ant_pixels: int = 500,
) -> int:
    """Select one healthy reference antenna for 1-antenna head training.

    Maximizes ``median(centered_cos) * log1p(n_ant)`` in coherent calibrator
    mode, or ``effective_good_frac * log1p(n_ant)`` in thermal-noise target
    mode. Guards against empty inputs and small datasets where no antenna
    reaches ``min_ant_pixels``.
    """
    a1 = np.asarray(ant1, dtype=np.int64)
    a2 = np.asarray(ant2, dtype=np.int64)
    nz_arr = np.asarray(nz, dtype=bool)
    lab_arr = np.asarray(lab, dtype=np.int64)
    cc_arr = np.asarray(centered_cos, dtype=np.float64)

    if not nz_arr.any():
        raise ValueError("no nonzero pixels available to select a reference antenna")

    uniq_ants = np.unique(np.concatenate([a1[nz_arr], a2[nz_arr]]))
    if len(uniq_ants) == 0:
        raise ValueError("no antennas found among nonzero pixels")

    eff_arr = np.asarray(list(effective_good_ids), dtype=np.int64)

    def _pick(threshold: int) -> tuple[int | None, float]:
        best_a: int | None = None
        best_score = float("-inf")
        for a in uniq_ants:
            ma = ((a1 == a) | (a2 == a)) & nz_arr
            cnt = int(ma.sum())
            if cnt < threshold:
                continue
            if coherent_sky:
                sc = float(np.median(cc_arr[ma])) * float(np.log1p(cnt))
            else:
                sc = float(np.isin(lab_arr[ma], eff_arr).mean()) * float(np.log1p(cnt))
            if sc > best_score:
                best_score = sc
                best_a = int(a)
        return best_a, best_score

    chosen, _ = _pick(int(min_ant_pixels))
    if chosen is None:
        chosen, _ = _pick(1)
    if chosen is None:
        raise ValueError("failed to select a valid reference antenna")
    return chosen


def detect_regime(
    sample: Mapping[str, Any],
    clusterer: Mapping[str, Any],
    *,
    phase_cos_floor: float = DEFAULT_PHASE_COS_FLOOR,
    min_group_pixels: int = 4,
    min_ant_pixels: int = 500,
    ant_names: Sequence[str] | None = None,
    role: str | None = None,
) -> RegimeDecision:
    """If ``role`` is given ("calibrator" or "target") it decides the regime; R_sky is still reported.

    Detect coherent-calibrator vs. thermal-noise-target regime using
    delay-invariant resultant length ``R_sky = median(R)`` over
    ``good | incoherent``-only spectra, and select a healthy ``ref_ant``."""
    x = np.asarray(sample["x"], dtype=np.float32)
    ant1 = np.asarray(sample["ant1"], dtype=np.int64)
    ant2 = np.asarray(sample["ant2"], dtype=np.int64)
    spw = np.asarray(sample["spw"], dtype=np.int64)
    pol = np.asarray(sample["pol"], dtype=np.int64)
    lab = np.asarray(clusterer["lab_sample"], dtype=np.int64)

    nz = x[:, 0] > 0.0
    if not nz.any():
        raise ValueError("sample has zero nonzero pixels; cannot detect regime")

    good_ids = tuple(sorted(int(g) for g in clusterer["good_ids"]))
    incoh_only = incoherent_only_cluster_ids(clusterer)
    sky_ids = tuple(sorted(set(good_ids) | set(incoh_only)))

    sky_mask = np.isin(lab, list(sky_ids)) & nz
    sky_med_cos = float(np.median(x[sky_mask, 1])) if sky_mask.any() else 0.0

    centered_cos, group_r, group_counts = compute_delay_centered_cos(
        x,
        ant1,
        ant2,
        spw,
        pol,
        ref_mask=sky_mask if sky_mask.any() else nz,
        min_group_pixels=2,
    )

    if sky_mask.any():
        sel = group_counts >= int(min_group_pixels)
        if not sel.any():
            sel = group_counts >= 2
        if sel.any():
            sky_resultant = float(np.median(group_r[sel]))
        else:
            sky_resultant = float(
                np.hypot(x[sky_mask, 1].mean(dtype=np.float64), x[sky_mask, 2].mean(dtype=np.float64))
            )
    else:
        sky_resultant = 0.0

    coherent_sky = sky_resultant >= float(phase_cos_floor)
    if role is not None:
        coherent_sky = role == "calibrator"
    effective_good_ids = good_ids if coherent_sky else sky_ids

    ref_ant = select_ref_ant(
        ant1,
        ant2,
        nz,
        lab,
        effective_good_ids,
        coherent_sky=coherent_sky,
        centered_cos=centered_cos,
        min_ant_pixels=min_ant_pixels,
    )
    ref_ant_name = (
        str(ant_names[ref_ant])
        if ant_names is not None and 0 <= ref_ant < len(ant_names)
        else None
    )

    return RegimeDecision(
        coherent_sky=bool(coherent_sky),
        sky_resultant=float(sky_resultant),
        sky_med_cos=float(sky_med_cos),
        threshold=float(phase_cos_floor),
        effective_good_ids=effective_good_ids,
        incoherent_only_ids=incoh_only,
        ref_ant=int(ref_ant),
        ref_ant_name=ref_ant_name,
    )


def detect_bad_ant_pols(
    sample: Mapping[str, Any],
    clusterer: Mapping[str, Any],
    regime: RegimeDecision,
    *,
    min_ant_pol_samples: int = 50,
    fault_frac_threshold: float = 0.5,
) -> list[tuple[int, int]]:
    """Per-antenna fault post-check catching bad/dead ``(antenna, pol)`` pairs
    even when they are not paired with ``regime.ref_ant``.

    An ``(antenna, pol)`` is flagged as bad only if more than
    ``fault_frac_threshold`` (default 50%) of its nonzero sample pixels belong
    to ``"antenna"``-tagged fault clusters outside ``regime.effective_good_ids``.
    """
    ant_fault_ids = antenna_fault_cluster_ids(clusterer, regime.effective_good_ids)
    if not ant_fault_ids:
        return []

    x = np.asarray(sample["x"], dtype=np.float32)
    ant1 = np.asarray(sample["ant1"], dtype=np.int64)
    ant2 = np.asarray(sample["ant2"], dtype=np.int64)
    pol = np.asarray(sample["pol"], dtype=np.int64)
    lab = np.asarray(clusterer["lab_sample"], dtype=np.int64)

    nz = x[:, 0] > 0.0
    if not nz.any():
        return []

    is_ant_fault = np.isin(lab, list(ant_fault_ids)) & nz
    uniq_ants = np.unique(np.concatenate([ant1[nz], ant2[nz]]))
    uniq_pols = np.unique(pol[nz])

    bad: list[tuple[int, int]] = []
    for a in uniq_ants:
        ma = ((ant1 == a) | (ant2 == a)) & nz
        for p in uniq_pols:
            map_ = ma & (pol == p)
            cnt = int(map_.sum())
            if cnt < int(min_ant_pol_samples):
                continue
            frac = float(is_ant_fault[map_].sum()) / float(cnt)
            if frac > float(fault_frac_threshold):
                bad.append((int(a), int(p)))
    return sorted(bad)


__all__ = [
    "antenna_fault_cluster_ids",
    "compute_delay_centered_cos",
    "detect_bad_ant_pols",
    "detect_regime",
    "incoherent_only_cluster_ids",
    "select_ref_ant",
]
