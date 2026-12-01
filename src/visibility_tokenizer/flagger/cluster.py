"""Sample Leiden kNN clustering, graph-majority closure, and structured physical naming.

100% CASA-free and AOFlagger-free.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import torch

from ..contracts import (
    DEFAULT_CHAN_EXTEND_FRAC,
    DEFAULT_KNN,
    DEFAULT_PCA_DIMS,
    DEFAULT_RESOLUTION,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
)
from ..encoder.dataset import V2VisDataset, pack_matching_groups, v2_pixel_batches

COHERENCE_FLOOR: float = float(np.exp(-0.5))  # 1 rad RMS adjacent-channel phase jitter


# ---------------------------------------------------------------------------
# 1. Robust Non-Parametric Statistics & Structured Physical Cluster Naming
# ---------------------------------------------------------------------------


def median_line_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Median line fit ``y = a + b * x``: slope = median over points of the median
    slope to every other point (repeated median, Siegel 1982; 50%
    breakdown, no tuning parameters). Returns ``(slope b, intercept a)``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(np.unique(x_arr)) < 2:
        return 0.0, float(np.median(y_arr)) if len(y_arr) else 0.0
    slopes = []
    for i in range(len(x_arr)):
        m = x_arr != x_arr[i]
        slopes.append(np.median((y_arr[m] - y_arr[i]) / (x_arr[m] - x_arr[i])))
    b = float(np.median(slopes))
    a = float(np.median(y_arr - b * x_arr))
    return b, a


def shortest_half_interval(r: np.ndarray) -> tuple[float, float, float]:
    """Densest 50% range ``[lo, hi]`` (narrowest interval holding half the points,
    Rousseeuw shortest half) and Gaussian-consistent
    scale of 1D array ``r`` (50% breakdown, no tuning parameters)."""
    r_arr = np.asarray(r, dtype=np.float64)
    r_arr = r_arr[np.isfinite(r_arr)]
    n = len(r_arr)
    if n == 0:
        return 0.0, 0.0, 1.0
    if n == 1:
        v = float(r_arr[0])
        return v, v, 1e-6
    rs = np.sort(r_arr)
    k = n // 2 + 1
    widths = rs[k - 1 :] - rs[: n - k + 1]
    best = int(np.argmin(widths))
    lo, hi = float(rs[best]), float(rs[best + k - 1])
    z75 = NormalDist().inv_cdf(0.75)
    sigma = max((hi - lo) / (2.0 * z75), 1e-6)
    return lo, hi, sigma


def shortest_half(r: np.ndarray) -> tuple[float, float]:
    """Densest 50% range location and Gaussian-consistent scale of 1D
    array ``r`` (50% breakdown, no tuning parameters)."""
    lo, hi, sigma = shortest_half_interval(r)
    return 0.5 * (lo + hi), sigma


def cluster_links(lab: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Symmetric ``(K, K)`` count of kNN edges between cluster pairs."""
    lab_arr = np.asarray(lab, dtype=np.int64)
    if len(lab_arr) == 0:
        return np.zeros((0, 0), dtype=np.int64)
    K = int(lab_arr.max()) + 1
    links = np.zeros((K, K), dtype=np.int64)
    if len(edges):
        e = np.asarray(edges, dtype=np.int64)
        np.add.at(links, (lab_arr[e[:, 0]], lab_arr[e[:, 1]]), 1)
    return links + links.T


def physical_blocks(names: Mapping[int, str]) -> np.ndarray:
    """Group clusters by physical category for plotting: ``good=0``, then each
    distinct reason category gets its own block id."""
    pos = [int(c) for c in names if int(c) >= 0]
    if not pos:
        return np.zeros(0, dtype=np.int64)
    K = max(pos) + 1
    block = np.zeros(K, dtype=np.int64)
    buckets: dict[str, int] = {"good": 0}
    for c in range(K):
        nm = names.get(c, "")
        key = "RFI" if nm.startswith("RFI") else nm
        if key not in buckets:
            buckets[key] = len(buckets)
        block[c] = buckets[key]
    return block


def continuum_reference(
    lab: np.ndarray,
    amp: np.ndarray,
    zero: np.ndarray,
    spw: np.ndarray,
    freq: np.ndarray,
    ant1: np.ndarray,
    ant2: np.ndarray,
    shadow: np.ndarray | None = None,
    edge: np.ndarray | None = None,
    t_scan: np.ndarray | None = None,
    ref_quantiles: tuple[float, float] = (1.0, 99.0),
) -> tuple[np.ndarray, float, float, float, float, float]:
    """Estimate expected clean continuum amplitude ``y_hat(freq, edge)`` and
    reference bounds ``[lo_r, hi_r]`` directly from array-wide non-zero
    clusters."""
    lab = np.asarray(lab)
    amp = np.asarray(amp, dtype=np.float64)
    zero = np.asarray(zero, dtype=bool)
    spw = np.asarray(spw, dtype=np.int64)
    freq = np.asarray(freq, dtype=np.float64)
    ant1 = np.asarray(ant1, dtype=np.int64)
    ant2 = np.asarray(ant2, dtype=np.int64)

    ids = [int(c) for c in np.unique(lab) if int(c) >= 0]
    cand_ids = []
    for c in ids:
        m = lab == c
        zf = float(zero[m].mean())
        top = int(np.bincount(np.concatenate([ant1[m], ant2[m]])).argmax())
        ant_sh = float(((ant1[m] == top) | (ant2[m] == top)).mean())
        sh = float(shadow[m].mean()) if shadow is not None else 0.0
        if zf <= 0.5 and ant_sh <= 0.5 and sh <= 0.5:
            cand_ids.append(c)
    cand_px = np.isin(lab, cand_ids) & ~zero if cand_ids else ~zero
    if not cand_px.any():
        cand_px = np.ones_like(zero, dtype=bool)

    uspw = np.unique(spw[cand_px])
    if len(uspw) >= 2:
        group_id = spw
        ugroups = uspw
    else:
        f_cand = freq[cand_px]
        f_min = float(f_cand.min())
        f_max = float(f_cand.max())
        span = f_max - f_min
        n_uniq_f = int(len(np.unique(f_cand)))
        if span > 0.0 and n_uniq_f >= 2:
            n_bins = min(16, n_uniq_f, max(2, int(cand_px.sum()) // 20))
            group_id = np.clip(
                np.floor((freq - f_min) / span * n_bins).astype(np.int64),
                0,
                n_bins - 1,
            )
            ugroups = np.unique(group_id[cand_px])
        else:
            group_id = spw
            ugroups = uspw

    lf_grp: list[float] = []
    y_grp_med: list[float] = []
    for g in ugroups:
        mg = cand_px & (group_id == g)
        lf_grp.append(float(np.log(np.clip(np.median(freq[mg]), 1e-6, None))))
        y_grp_med.append(float(np.median(amp[mg])))
    lf_arr = np.asarray(lf_grp, dtype=np.float64)
    y_arr = np.asarray(y_grp_med, dtype=np.float64)

    slope, intercept = median_line_fit(lf_arr, y_arr)
    y_hat = intercept + slope * np.log(np.clip(freq, 1e-6, None))

    grp_err = np.abs(y_arr - (intercept + slope * lf_arr))
    clean_groups = ugroups[grp_err <= np.median(grp_err) + 1e-12]
    in_clean_group = np.isin(group_id, clean_groups)

    delta = np.zeros_like(y_hat)
    if edge is not None and (cand_px & in_clean_group).any():
        edge_arr = np.asarray(edge)
        for e in np.unique(edge_arr[cand_px & in_clean_group]):
            me = cand_px & in_clean_group & (edge_arr == e)
            if int(me.sum()) >= 2:
                lo_e, hi_e, _ = shortest_half_interval(amp[me] - y_hat[me])
                if hi_e < 0.0:
                    delta[edge_arr == e] = 0.5 * (lo_e + hi_e)

    r = amp - (y_hat + delta)
    ref_pool = cand_px & in_clean_group
    if not ref_pool.any():
        ref_pool = cand_px
    mu_r, sig_r = shortest_half(r[ref_pool])
    nd = NormalDist()
    z_lo = nd.inv_cdf(ref_quantiles[0] / 100.0)
    z_hi = nd.inv_cdf(ref_quantiles[1] / 100.0)
    lo_r = float(mu_r + z_lo * sig_r)
    hi_r = float(mu_r + z_hi * sig_r)
    core_px = cand_px & (r >= lo_r) & (r <= hi_r)
    t_early = (
        float(np.percentile(t_scan[core_px], ref_quantiles[0]))
        if t_scan is not None and core_px.any()
        else float("-inf")
    )
    return r, lo_r, hi_r, t_early, float(slope), float(intercept)


def name_clusters(
    lab: np.ndarray,
    amp: np.ndarray,
    zero: np.ndarray,
    spw: np.ndarray,
    chan: np.ndarray,
    freq: np.ndarray,
    ant1: np.ndarray,
    ant2: np.ndarray,
    *,
    shadow: np.ndarray | None = None,
    t_scan: np.ndarray | None = None,
    el: np.ndarray | None = None,
    good_ids: Sequence[int] | None = None,
    edge: np.ndarray | None = None,
    bbf: np.ndarray | None = None,
    pol: np.ndarray | None = None,
    npol: int | None = None,
    ref_out: tuple[np.ndarray, float, float, float, float, float] | None = None,
    phase_step: np.ndarray | None = None,
) -> tuple[dict[int, str], dict[int, str], dict[int, set[str]]]:
    """Name each cluster from its physical properties and emit structured ``tags``.

    Returns:
        ``(names, reasons, tags)`` where ``tags[cid]`` is a ``set[str]`` drawn
        from ``{"good", "noise", "zeros", "shadowed", "RFI", "faint",
        "incoherent", "not_on_source", "antenna"}``.
    """
    del el, bbf
    lab = np.asarray(lab)
    amp = np.asarray(amp, dtype=np.float64)
    zero = np.asarray(zero, dtype=bool)
    spw = np.asarray(spw, dtype=np.int64)
    chan = np.asarray(chan, dtype=np.int64)
    freq = np.asarray(freq, dtype=np.float64)
    ant1 = np.asarray(ant1, dtype=np.int64)
    ant2 = np.asarray(ant2, dtype=np.int64)

    chan_stride = int(chan.max()) + 1 if len(chan) else 1
    keys, col = np.unique(spw * chan_stride + chan, return_inverse=True)
    col_freq = np.zeros(len(keys), dtype=np.float64)
    col_freq[col] = freq
    order = np.argsort(col_freq)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    n_col = np.bincount(col, minlength=len(keys)).clip(min=1)

    ids = sorted(int(c) for c in np.unique(lab))
    if ref_out is None:
        r, lo_r, hi_r, t_early, _, _ = continuum_reference(
            lab,
            amp,
            zero,
            spw,
            freq,
            ant1,
            ant2,
            shadow=shadow,
            edge=edge,
            t_scan=t_scan,
        )
    else:
        r, lo_r, hi_r, t_early, _, _ = ref_out

    good_override = set(int(g) for g in good_ids) if good_ids is not None else None
    names: dict[int, str] = {}
    reasons: dict[int, str] = {}
    tags: dict[int, set[str]] = {}

    for c in ids:
        m = lab == c
        parts: list[str] = []
        ctags: set[str] = set()
        zf = float(zero[m].mean())
        top = int(np.bincount(np.concatenate([ant1[m], ant2[m]])).argmax())
        share = float(((ant1[m] == top) | (ant2[m] == top)).mean())
        cs = np.bincount(col[m], minlength=len(keys)) / n_col
        in_stripe = float((cs[col[m]] > 0.5).mean())
        rmed = float(np.median(r[m]))
        sh = float(shadow[m].mean()) if shadow is not None else float("nan")
        ts = float(np.median(t_scan[m])) if t_scan is not None else float("nan")

        if c == -1:
            name = "noise"
            ctags.add("noise")
        elif good_override is not None and c in good_override:
            name = "good"
            ctags.add("good")
        else:
            coh = float("nan")
            if phase_step is not None:
                m_nz = m & (~zero)
                if m_nz.any():
                    ps = np.asarray(phase_step[m_nz], dtype=np.float64)
                    coh = float(np.hypot(ps[:, 0].mean(), ps[:, 1].mean()))
            is_incoherent = np.isfinite(coh) and coh < COHERENCE_FLOOR

            if zf > 0.5:
                parts.append("zeros")
                ctags.add("zeros")
            if np.isfinite(sh) and sh > 0.5:
                parts.append("shadowed")
                ctags.add("shadowed")
            if rmed > hi_r:
                ctags.add("RFI")
                if in_stripe > 0.5:
                    ch = np.sort(rank[cs > 0.5])
                    runs = np.split(ch, np.flatnonzero(np.diff(ch) > 1) + 1)
                    f_ord = col_freq[order]
                    txt = ", ".join(
                        f"{f_ord[rn[0]]:.3f}-{f_ord[rn[-1]]:.3f}" for rn in runs[:3]
                    )
                    more = f" +{len(runs) - 3} more" if len(runs) > 3 else ""
                    parts.append(f"RFI {txt}{more} GHz ({len(ch)} ch)")
                else:
                    parts.append("RFI")
            elif zf <= 0.5 and phase_step is not None:
                if is_incoherent:
                    if rmed < lo_r:
                        parts.append("faint")
                        ctags.add("faint")
                    else:
                        parts.append("incoherent")
                        ctags.add("incoherent")
            elif zf <= 0.5 and rmed < lo_r:
                if np.isfinite(ts) and ts < t_early:
                    parts.append("not on source")
                    ctags.add("not_on_source")
                else:
                    parts.append("faint")
                    ctags.add("faint")

            if share > 0.5 and (phase_step is None or bool(parts)):
                ctags.add("antenna")
                ant_tag = f"antenna {top}"
                if pol is not None:
                    pol_arr = np.asarray(pol, dtype=np.int64)
                    npol_obs = (
                        int(npol)
                        if npol is not None
                        else (int(pol_arr.max()) + 1 if len(pol_arr) else 1)
                    )
                    m_ant = m & ((ant1 == top) | (ant2 == top))
                    pc = np.bincount(pol_arr[m_ant], minlength=max(npol_obs, 1))
                    p_dom = int(pc.argmax())
                    p_share = float(pc[p_dom]) / max(int(m_ant.sum()), 1)
                    if npol_obs > 1 and p_share > 0.5 * (1.0 + 1.0 / npol_obs):
                        ant_tag = f"antenna {top} pol {p_dom}"
                parts.insert(1 if (parts and parts[0] == "zeros") else 0, ant_tag)

            if parts:
                name = ", ".join(parts)
            else:
                name = "good"
                ctags.add("good")

        names[c] = name
        tags[c] = ctags
        if "good" not in ctags and "noise" not in ctags:
            reasons[c] = name

    return names, reasons, tags


def propagate_rfi_by_graph(
    names: Mapping[int, str],
    reasons: Mapping[int, str],
    tags: Mapping[int, set[str]],
    links: np.ndarray,
) -> tuple[dict[int, str], dict[int, str], dict[int, set[str]]]:
    """Promote ``good`` clusters whose strict majority (> 50%) of external kNN
    graph edges connect into the RFI lobe, iterated to a fixed point."""
    out_names = {int(k): str(v) for k, v in names.items()}
    out_reasons = {int(k): str(v) for k, v in reasons.items()}
    out_tags = {int(k): set(v) for k, v in tags.items()}

    adj = np.asarray(links, dtype=np.float64)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] == 0:
        return out_names, out_reasons, out_tags
    adj = adj.copy()
    np.fill_diagonal(adj, 0.0)

    rfi_set = {cid for cid, tset in out_tags.items() if "RFI" in tset}
    if not rfi_set:
        return out_names, out_reasons, out_tags

    n_k = adj.shape[0]
    while True:
        rfi_idx = [c for c in rfi_set if 0 <= c < n_k]
        added: list[int] = []
        for cid, tset in out_tags.items():
            if tset != {"good"} or cid < 0 or cid >= n_k:
                continue
            ext = float(adj[cid].sum())
            if ext <= 0.0:
                continue
            if float(adj[cid, rfi_idx].sum()) > 0.5 * ext:
                added.append(cid)
        if not added:
            break
        for cid in added:
            rfi_set.add(cid)
            out_names[cid] = "RFI"
            out_reasons[cid] = "RFI"
            out_tags[cid] = {"RFI"}
    return out_names, out_reasons, out_tags


# ---------------------------------------------------------------------------
# 2. Persistence Helpers
# ---------------------------------------------------------------------------


def save_sample(sample: Mapping[str, Any], path: str | Path) -> Path:
    """Save a ``sample_latents`` dictionary to a ``.npz`` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    for k, v in sample.items():
        if isinstance(v, (np.ndarray, np.generic)):
            payload[k] = v
        elif isinstance(v, (bool, np.bool_)):
            payload[k] = np.bool_(v)
        elif isinstance(v, (int, np.integer)):
            payload[k] = np.int64(v)
        elif isinstance(v, (float, np.floating)):
            payload[k] = np.float64(v)
        elif isinstance(v, str):
            payload[k] = np.asarray(v)
        else:
            payload[k] = np.asarray(v)
    np.savez(out, **payload)
    return out


def load_sample(path: str | Path) -> dict[str, Any]:
    """Load a ``sample_latents`` dictionary from a ``.npz`` file."""
    out: dict[str, Any] = {}
    with np.load(Path(path), allow_pickle=False) as z:
        for k in z.files:
            arr = z[k]
            if arr.ndim == 0:
                if arr.dtype.kind in ("U", "S"):
                    out[k] = str(arr.item())
                else:
                    out[k] = arr.item()
            else:
                out[k] = np.array(arr)
    return out


def save_clusterer(clusterer: Mapping[str, Any], path: str | Path) -> Path:
    """Save a ``fit_leiden_clusterer`` dictionary to a ``.npz`` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    for k, v in clusterer.items():
        if k in ("names", "reasons"):
            payload[k] = np.asarray(
                json.dumps({int(cid): str(val) for cid, val in v.items()})
            )
        elif k == "tags":
            payload[k] = np.asarray(
                json.dumps({int(cid): sorted(str(t) for t in val) for cid, val in v.items()})
            )
        elif k == "good_ids":
            payload[k] = np.asarray(v, dtype=np.int16)
        elif isinstance(v, (np.ndarray, np.generic)):
            payload[k] = v
        elif isinstance(v, (bool, np.bool_)):
            payload[k] = np.bool_(v)
        elif isinstance(v, (int, np.integer)):
            payload[k] = np.int64(v)
        elif isinstance(v, (float, np.floating)):
            payload[k] = np.float64(v)
        elif isinstance(v, str):
            payload[k] = np.asarray(v)
        else:
            payload[k] = np.asarray(v)
    np.savez(out, **payload)
    return out


def load_clusterer(path: str | Path) -> dict[str, Any]:
    """Load a ``fit_leiden_clusterer`` dictionary from a ``.npz`` file."""
    out: dict[str, Any] = {}
    with np.load(Path(path), allow_pickle=False) as z:
        for k in z.files:
            arr = z[k]
            if k in ("names", "reasons"):
                raw = json.loads(str(arr.item()))
                out[k] = {int(cid): str(val) for cid, val in raw.items()}
            elif k == "tags":
                raw = json.loads(str(arr.item()))
                out[k] = {int(cid): set(str(t) for t in val) for cid, val in raw.items()}
            elif k == "good_ids":
                out[k] = [int(x) for x in np.asarray(arr).ravel().tolist()]
            elif arr.ndim == 0:
                if arr.dtype.kind in ("U", "S"):
                    out[k] = str(arr.item())
                else:
                    out[k] = arr.item()
            else:
                out[k] = np.array(arr)
    return out


def as_sample(sample: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(sample, (str, Path)):
        return load_sample(sample)
    return sample


def as_clusterer(clusterer: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(clusterer, (str, Path)):
        return load_clusterer(clusterer)
    return clusterer


# ---------------------------------------------------------------------------
# 3. Latent Sampling Over Chunked V2VisDataset
# ---------------------------------------------------------------------------


def _infer_native_dir(ds: V2VisDataset, native_dir: str | Path | None) -> Path | None:
    if native_dir is not None:
        return Path(native_dir)
    if not ds.fields:
        return None
    fld = ds.fields[0]
    for v in fld.V.values():
        fn = getattr(v, "filename", None)
        if fn:
            cand = Path(fn).parent
            if cand.is_dir():
                return cand
    return None


def _load_spw_meta_cache(
    ds: V2VisDataset,
    nd: Path | None,
) -> tuple[dict[int, dict[str, np.ndarray]], np.ndarray]:
    meta_cache: dict[int, dict[str, np.ndarray]] = {}
    ant_diam = np.zeros(0, dtype=np.float64)
    if nd is None or not ds.fields:
        return meta_cache, ant_diam
    for s in sorted(ds.fields[0].V):
        mp = nd / f"spw{s}_meta.npz"
        if not mp.exists():
            continue
        with np.load(mp) as m:
            entry: dict[str, np.ndarray] = {
                "chan_freq": np.asarray(m["chan_freq"], dtype=np.float64).ravel(),
                "time": np.asarray(m["time"], dtype=np.float64),
                "uvw": np.asarray(m["uvw"], dtype=np.float64),
            }
            if len(ant_diam) == 0 and "ant_diameter" in m.files:
                ant_diam = np.asarray(m["ant_diameter"], dtype=np.float64).ravel()
        meta_cache[s] = entry
    return meta_cache, ant_diam


def _fallback_chan_freq(
    ds: V2VisDataset, fi: int, spw_id: int, c_start: int, c_stop: int
) -> np.ndarray:
    fld = ds.fields[fi]
    chunks = fld.spw_chunks[spw_id]
    sign = -1.0 if (len(chunks) >= 2 and chunks[1].center_freq < chunks[0].center_freq) else 1.0
    cw = float(fld.chan_width[spw_id])
    n_u = c_stop - c_start
    cen = 0.0
    for u in chunks:
        if u.c_start == c_start and u.c_stop == c_stop:
            cen = float(u.center_freq)
            break
    ci = np.arange(n_u, dtype=np.float64)
    return cen + sign * (ci - 0.5 * (n_u - 1)) * cw


def sample_latents(
    model: torch.nn.Module,
    ds: V2VisDataset,
    n_samples: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    device: str | torch.device = "cpu",
    *,
    native_dir: str | Path | None = None,
    max_batch_groups: int = 8,
    max_batch_tokens: int = 2_000_000,
    windows_per_chunk: int | None = None,
) -> dict[str, Any]:
    """Uniformly sample ``~n_samples`` real ``(row, pol, chan)`` pixel latents
    across all virtual chunks of ``ds``.

    ``windows_per_chunk=None`` encodes every group. An integer ``k`` encodes only
    ``k`` random time windows per ``(field, scan, chunk)`` and up-weights their
    pixel draw by ``n_windows / k``, so the sample stays uniform in expectation.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if len(ds.fields) != 1:
        raise ValueError(
            f"sample_latents expects a single-field V2VisDataset, got {len(ds.fields)}"
        )

    fld = ds.fields[0]
    total = sum(int(len(fld.V[s])) * int(ds.npol) * int(fld.nchan[s]) for s in fld.V)
    if total == 0:
        raise ValueError("dataset has zero visibility pixels")

    nd = _infer_native_dir(ds, native_dir)
    meta_cache, ant_diam = _load_spw_meta_cache(ds, nd)

    p = min(1.0, float(n_samples) / float(total))
    rng = np.random.default_rng(seed)

    cols = (
        "h",
        "x",
        "spw",
        "chan",
        "pol",
        "row",
        "ant1",
        "ant2",
        "time",
        "freq",
        "t_scan",
        "el",
        "bl_len",
        "uv",
        "edge",
        "bbf",
    )
    keep: dict[str, list[np.ndarray]] = {k: [] for k in cols}

    group_ids, p_group = _select_sample_groups(ds, windows_per_chunk, p, rng)

    was_training = model.training
    model.eval()
    try:
        dev = torch.device(device)
        group_batches = pack_matching_groups(
            ds,
            group_ids,
            max_batch_groups=max_batch_groups,
            max_batch_tokens=max_batch_tokens,
        )
        with torch.no_grad():
            for batch in v2_pixel_batches(ds, group_batches, device=dev):
                mask = torch.zeros_like(batch.ok)
                _, _, h = model.forward_batch(batch, mask, mask_style=None)
                B, T, S = batch.row.shape[:3]
                ok_cpu = batch.ok.cpu().numpy()
                x_cpu = batch.x.cpu().numpy()
                for b_i in range(B):
                    p_b = p if p_group is None else p_group[int(batch.group_ids[b_i])]
                    for si in range(S):
                        spw_id, c_start, c_stop = batch.chunk_meta[b_i][si]
                        if spw_id < 0:
                            continue
                        chunk_len = c_stop - c_start
                        nchan_parent = int(fld.nchan[spw_id])
                        spw_meta = meta_cache.get(spw_id)
                        cf_chunk = (
                            spw_meta["chan_freq"][c_start:c_stop]
                            if spw_meta is not None
                            else _fallback_chan_freq(ds, 0, spw_id, c_start, c_stop)
                        )
                        for ti in range(T):
                            rows = batch.row[b_i, ti, si]
                            if not (rows >= 0).any():
                                continue
                            ok_np = ok_cpu[b_i, ti, si, :, :, :chunk_len]
                            draw = ok_np & (rng.random(ok_np.shape) < p_b)
                            bi, pi_, ci = np.nonzero(draw)
                            if not len(bi):
                                continue
                            h_sel = (
                                h[b_i, ti, si, :, :, :chunk_len][
                                    torch.from_numpy(bi).to(dev),
                                    torch.from_numpy(pi_).to(dev),
                                    torch.from_numpy(ci).to(dev),
                                ]
                                .cpu()
                                .numpy()
                                .astype(np.float32, copy=False)
                            )
                            x_sel = x_cpu[b_i, ti, si, bi, pi_, ci].astype(
                                np.float32, copy=False
                            )
                            r = rows[bi]
                            loc = ds.row_local[r]
                            orig_chan = (c_start + ci).astype(np.int64, copy=False)
                            edge_sel = np.minimum(orig_chan, nchan_parent - 1 - orig_chan)
                            if fld.bb_frac is not None and spw_id in fld.bb_frac:
                                bbf_sel = fld.bb_frac[spw_id][orig_chan].astype(
                                    np.float32, copy=False
                                )
                            else:
                                bbf_sel = np.full(len(bi), np.nan, dtype=np.float32)

                            if spw_meta is not None:
                                time_sel = spw_meta["time"][loc]
                                uv_sel = np.linalg.norm(spw_meta["uvw"][loc][:, :2], axis=1)
                            else:
                                time_sel = ds.tkey_all[r].astype(np.float64) / 1000.0
                                uv_sel = ds.bl_len_all[r].astype(np.float64)

                            keep["h"].append(h_sel)
                            keep["x"].append(x_sel)
                            keep["spw"].append(np.full(len(bi), spw_id, dtype=np.int64))
                            keep["chan"].append(orig_chan)
                            keep["pol"].append(pi_.astype(np.int64, copy=False))
                            keep["row"].append(loc.astype(np.int64, copy=False))
                            keep["ant1"].append(ds.ant1_all[r].astype(np.int64, copy=False))
                            keep["ant2"].append(ds.ant2_all[r].astype(np.int64, copy=False))
                            keep["time"].append(time_sel.astype(np.float64, copy=False))
                            keep["freq"].append(cf_chunk[ci].astype(np.float64, copy=False))
                            keep["t_scan"].append(ds.t_scan_all[r].astype(np.float32, copy=False))
                            keep["el"].append(ds.el_all[r].astype(np.float32, copy=False))
                            keep["bl_len"].append(ds.bl_len_all[r].astype(np.float32, copy=False))
                            keep["uv"].append(uv_sel.astype(np.float64, copy=False))
                            keep["edge"].append(edge_sel.astype(np.int64, copy=False))
                            keep["bbf"].append(bbf_sel)
    finally:
        if was_training:
            model.train()

    if not keep["spw"]:
        retry_n = min(total, max(int(n_samples) * 8, 64))
        if retry_n > n_samples:
            retry_out = sample_latents(
                model,
                ds,
                n_samples=retry_n,
                seed=seed + 1,
                device=device,
                native_dir=nd,
                max_batch_groups=max_batch_groups,
                max_batch_tokens=max_batch_tokens,
                windows_per_chunk=windows_per_chunk,
            )
            n_got = len(retry_out["spw"])
            if n_got > n_samples:
                sel = np.sort(
                    np.random.default_rng(seed + 2).choice(
                        n_got, size=int(n_samples), replace=False
                    )
                )
                for k in cols:
                    retry_out[k] = retry_out[k][sel]
            retry_out["p"] = float(p)
            return retry_out
        raise RuntimeError("sample_latents drew zero valid pixels despite p == 1.0")

    out: dict[str, Any] = {k: np.concatenate(v, axis=0) for k, v in keep.items()}
    out["ant_diameter"] = ant_diam
    out["npol"] = int(ds.npol)
    out["sigma"] = float(fld.sigma)
    out["ref"] = float(fld.ref)
    out["amp_mode"] = str(ds.amp_mode)
    out["total"] = int(total)
    out["p"] = float(p)
    out["native_dir"] = str(nd) if nd is not None else ""
    out["has_meta"] = bool(ds.has_meta)
    out["n_groups_encoded"] = int(ds.n_groups if group_ids is None else len(group_ids))
    out["n_groups_total"] = int(ds.n_groups)
    return out


def _select_sample_groups(
    ds: V2VisDataset,
    windows_per_chunk: int | None,
    p: float,
    rng: np.random.Generator,
) -> tuple[list[int] | None, dict[int, float] | None]:
    """Pick ``windows_per_chunk`` random time windows per ``(field, scan, chunk)``.

    Returns ``(None, None)`` for the full pass. Otherwise the chosen group ids and
    a per-group draw probability ``min(1, p * n_windows / k)``.
    """
    if windows_per_chunk is None:
        return None, None
    k = int(windows_per_chunk)
    if k < 1:
        raise ValueError(f"windows_per_chunk must be >= 1, got {windows_per_chunk}")
    keys = np.asarray(ds.group_keys)
    if keys.ndim != 2 or keys.shape[1] != 4:
        raise ValueError("windows_per_chunk needs a group_by_chunk=True dataset")
    strata = np.delete(keys, 2, axis=1)  # (field, scan, chunk rank)
    _, inv = np.unique(strata, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    chosen: list[int] = []
    p_group: dict[int, float] = {}
    for s in range(int(inv.max()) + 1):
        cand = np.flatnonzero(inv == s)
        n_pick = min(k, len(cand))
        pick = rng.choice(cand, size=n_pick, replace=False)
        p_g = min(1.0, p * len(cand) / n_pick)
        for g in pick:
            chosen.append(int(g))
            p_group[int(g)] = p_g
    chosen.sort()
    return chosen, p_group


# ---------------------------------------------------------------------------
# 4. Leiden Clustering, Centroids & Structured Physical Naming
# ---------------------------------------------------------------------------


def fit_leiden_clusterer(
    sample: Mapping[str, Any] | str | Path,
    pca_dims: int = DEFAULT_PCA_DIMS,
    knn: int = DEFAULT_KNN,
    resolution: float = DEFAULT_RESOLUTION,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Standardize, PCA, kNN graph, Leiden partition, per-cluster centroids,
    structured physical tags, and graph-majority RFI closure."""
    import igraph as ig
    import leidenalg
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    if pca_dims < 1:
        raise ValueError(f"pca_dims must be >= 1, got {pca_dims}")
    if knn < 1:
        raise ValueError(f"knn must be >= 1, got {knn}")
    if resolution <= 0.0:
        raise ValueError(f"resolution must be > 0, got {resolution}")

    s = as_sample(sample)
    H = np.asarray(s["h"], dtype=np.float32)
    if H.ndim != 2 or len(H) == 0:
        raise ValueError(f"sample['h'] must be non-empty 2D, got shape {H.shape}")

    mu = H.mean(axis=0).astype(np.float32)
    sd = (H.std(axis=0) + 1e-6).astype(np.float32)
    X = (H - mu) / sd

    n_pc = min(int(pca_dims), X.shape[1], len(X))
    pca = PCA(n_components=n_pc, random_state=seed).fit(X)
    Xp = pca.transform(X).astype(np.float32)

    if len(Xp) == 1:
        lab = np.zeros(1, dtype=np.int16)
        edges = np.empty((0, 2), dtype=np.int64)
        modularity = 0.0
    else:
        k_eff = min(int(knn), len(Xp) - 1)
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(Xp).kneighbors(Xp, return_distance=False)
        edges = np.stack([np.repeat(np.arange(len(Xp)), k_eff), nn[:, 1:].ravel()], axis=1)
        g = ig.Graph(n=len(Xp), edges=edges.tolist()).simplify()
        if resolution == 1.0:
            part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, seed=seed)
        else:
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=float(resolution),
                seed=seed,
            )
        lab = np.asarray(part.membership, dtype=np.int16)
        modularity = float(g.modularity(lab.tolist()))

    K = int(lab.max()) + 1
    centroids = np.zeros((K, Xp.shape[1]), dtype=np.float32)
    cluster_ids = np.arange(K, dtype=np.int16)
    for k in range(K):
        mk = lab == k
        if mk.any():
            centroids[k] = Xp[mk].mean(axis=0)

    links = cluster_links(lab, edges)

    x_arr = np.asarray(s["x"], dtype=np.float32)
    amp_s = x_arr[:, 0]
    zero_s = x_arr[:, 0] == 0.0

    ant1 = np.asarray(s["ant1"], dtype=np.int64)
    ant2 = np.asarray(s["ant2"], dtype=np.int64)
    shadow = None
    if "ant_diameter" in s and "uv" in s:
        diam = np.asarray(s["ant_diameter"], dtype=np.float64).ravel()
        uv = np.asarray(s["uv"], dtype=np.float64).ravel()
        if len(diam) > 0 and len(uv) == len(ant1):
            max_a = int(max(ant1.max(), ant2.max())) if len(ant1) else -1
            if max_a < len(diam):
                shadow = uv < np.maximum(diam[ant1], diam[ant2])

    edge = np.asarray(s["edge"], dtype=np.int64) if "edge" in s else None
    bbf = np.asarray(s["bbf"], dtype=np.float32) if "bbf" in s else None
    t_scan = np.asarray(s["t_scan"], dtype=np.float32) if "t_scan" in s else None
    el = np.asarray(s["el"], dtype=np.float32) if "el" in s else None
    pol = np.asarray(s["pol"], dtype=np.int64) if "pol" in s else None
    npol = int(s["npol"]) if "npol" in s else None
    freq_ghz = np.asarray(s["freq"], dtype=np.float64) / 1e9

    ref_out = continuum_reference(
        lab,
        amp_s,
        zero_s,
        np.asarray(s["spw"], dtype=np.int64),
        freq_ghz,
        ant1,
        ant2,
        shadow=shadow,
        edge=edge,
        t_scan=t_scan,
    )
    _, lo_r, hi_r, _, slope, intercept = ref_out
    names, reasons, tags = name_clusters(
        lab,
        amp_s,
        zero_s,
        np.asarray(s["spw"], dtype=np.int64),
        np.asarray(s["chan"], dtype=np.int64),
        freq_ghz,
        ant1,
        ant2,
        shadow=shadow,
        t_scan=t_scan,
        el=el,
        edge=edge,
        bbf=bbf,
        pol=pol,
        npol=npol,
        ref_out=ref_out,
        phase_step=x_arr[:, 1:3],
    )
    names, reasons, tags = propagate_rfi_by_graph(names, reasons, tags, links)
    block = physical_blocks(names)
    good_ids = sorted(int(k) for k, tset in tags.items() if tset == {"good"})

    return {
        "mu": mu,
        "sd": sd,
        "pca_mean": pca.mean_.astype(np.float32),
        "pca_components": pca.components_.astype(np.float32),
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32),
        "Xp_sample": Xp,
        "lab_sample": lab,
        "centroids": centroids,
        "cluster_ids": cluster_ids,
        "names": names,
        "reasons": reasons,
        "tags": tags,
        "good_ids": good_ids,
        "links": links,
        "block": block,
        "modularity": modularity,
        "resolution": float(resolution),
        "sigma": float(s["sigma"]) if "sigma" in s else 1.0,
        "ref": float(s["ref"]) if "ref" in s else 1.0,
        "amp_mode": str(s["amp_mode"]) if "amp_mode" in s else "continuum_ratio",
        "continuum_slope": float(slope),
        "continuum_intercept": float(intercept),
        "continuum_lo": float(lo_r),
        "continuum_hi": float(hi_r),
    }


def _project_pca(clusterer: Mapping[str, Any], H: np.ndarray) -> np.ndarray:
    H_f = np.asarray(H, dtype=np.float32)
    mu = np.asarray(clusterer["mu"], dtype=np.float32)
    sd = np.asarray(clusterer["sd"], dtype=np.float32)
    pm = np.asarray(clusterer["pca_mean"], dtype=np.float32)
    comp = np.asarray(clusterer["pca_components"], dtype=np.float32)
    return ((H_f - mu) / sd - pm) @ comp.T


def project_latents(
    clusterer: Mapping[str, Any] | str | Path,
    new_sample: Mapping[str, Any] | str | Path,
    method: str = "1nn",
) -> dict[str, Any]:
    """Project ``new_sample`` into ``clusterer``'s PCA space."""
    from sklearn.neighbors import NearestNeighbors

    if method not in ("1nn", "centroid"):
        raise ValueError(f"method must be '1nn' or 'centroid', got {method!r}")

    c = as_clusterer(clusterer)
    s = as_sample(new_sample)
    z = _project_pca(c, np.asarray(s["h"], dtype=np.float32))
    Xs = np.asarray(c["Xp_sample"], dtype=np.float32)
    lab_s = np.asarray(c["lab_sample"], dtype=np.int16)
    names = {int(k): str(v) for k, v in c["names"].items()}
    good_ids = [int(g) for g in c["good_ids"]]
    K = int(lab_s.max()) + 1 if len(lab_s) else 0

    if method == "1nn":
        if len(Xs) >= 2:
            nn_fit = NearestNeighbors(n_neighbors=2).fit(Xs)
            d_in = nn_fit.kneighbors(Xs)[0][:, 1].astype(np.float32)
        else:
            nn_fit = NearestNeighbors(n_neighbors=1).fit(Xs)
            d_in = np.zeros(len(Xs), dtype=np.float32)
        d_new_arr, idx = nn_fit.kneighbors(z, n_neighbors=1)
        d_new = d_new_arr[:, 0].astype(np.float32)
        lab = lab_s[idx[:, 0]].astype(np.int16)
    else:
        centroids = np.asarray(c["centroids"], dtype=np.float32)
        cids = np.asarray(c["cluster_ids"], dtype=np.int16)
        cid_to_row = {int(cid): i for i, cid in enumerate(cids.tolist())}
        fit_rows = np.array([cid_to_row[int(v)] for v in lab_s.tolist()], dtype=np.int64)
        d_in = np.linalg.norm(Xs - centroids[fit_rows], axis=1).astype(np.float32)

        n_new = len(z)
        d_new = np.empty(n_new, dtype=np.float32)
        lab = np.empty(n_new, dtype=np.int16)
        blk = 65536
        for i in range(0, n_new, blk):
            zb = z[i : i + blk]
            dists = np.linalg.norm(zb[:, None, :] - centroids[None, :, :], axis=-1)
            best = np.argmin(dists, axis=1)
            d_new[i : i + blk] = dists[np.arange(len(zb)), best]
            lab[i : i + blk] = cids[best]

    fit_med = float(np.median(d_in)) if len(d_in) else 0.0
    fit_p90 = float(np.percentile(d_in, 90)) if len(d_in) else 0.0
    new_med = float(np.median(d_new)) if len(d_new) else 0.0
    new_p90 = float(np.percentile(d_new, 90)) if len(d_new) else 0.0

    per_cluster: dict[int, dict[str, Any]] = {}
    for k in range(K):
        m = lab == k
        mf = lab_s == k
        per_cluster[k] = {
            "name": names.get(k, ""),
            "new_share": float(m.mean()) if len(lab) else 0.0,
            "fit_median": float(np.median(d_in[mf])) if mf.any() else float("nan"),
            "new_median": float(np.median(d_new[m])) if m.any() else float("nan"),
            "fit_p90": float(np.percentile(d_in[mf], 90)) if mf.any() else float("nan"),
            "new_p90": float(np.percentile(d_new[m], 90)) if m.any() else float("nan"),
        }

    return {
        "method": method,
        "lab": lab,
        "dist": d_new,
        "z": z,
        "new_median_dist": new_med,
        "new_p90_dist": new_p90,
        "fit_median_dist": fit_med,
        "fit_p90_dist": fit_p90,
        "dist_ratio_median": float(new_med / max(fit_med, 1e-12)),
        "good_share_new": float(np.isin(lab, good_ids).mean()) if len(lab) else 0.0,
        "good_share_fit": float(np.isin(lab_s, good_ids).mean()) if len(lab_s) else 0.0,
        "per_cluster": per_cluster,
    }


def labels_to_masks(
    labels_dir: str | Path,
    clusterer: Mapping[str, Any] | str | Path | None,
    out_dir: str | Path,
    keep_ids: Sequence[int] | None = None,
    *,
    chan_extend_frac: float | None = DEFAULT_CHAN_EXTEND_FRAC,
    mask_label: str = "clusters",
) -> dict[int, Path]:
    """Convert 3D ``(nrow, npol, nchan)`` ``spw{s}_labels.npy`` into boolean
    ``spw{s}_{mask_label}.npy`` masks (``True`` = flag)."""
    if chan_extend_frac is not None and not (0.0 < float(chan_extend_frac) <= 1.0):
        raise ValueError(f"chan_extend_frac must be in (0, 1] or None, got {chan_extend_frac}")
    ld = Path(labels_dir)
    od = Path(out_dir)

    if keep_ids is not None:
        keep_sorted = sorted(set(int(k) for k in keep_ids))
    else:
        if clusterer is None:
            raise ValueError("either clusterer or keep_ids must be provided")
        c = as_clusterer(clusterer)
        keep_sorted = sorted(int(g) for g in c["good_ids"])

    label_files = sorted(
        ld.glob("spw*_labels.npy"),
        key=lambda q: int(q.name[3:].split("_")[0]),
    )
    if not label_files:
        raise FileNotFoundError(f"no spw*_labels.npy found in {ld}")

    keep_arr = np.array(keep_sorted, dtype=np.int16)
    od.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    for p in label_files:
        s = int(p.name[3:].split("_")[0])
        lab = np.load(p)
        if lab.ndim != 3:
            raise ValueError(
                f"{p}: expected 3D (nrow, npol, nchan) labels, got shape {lab.shape}"
            )
        mask = ~np.isin(lab, keep_arr)
        if chan_extend_frac is not None and mask.shape[0] > 0 and mask.shape[1] > 0:
            ch_frac = mask.mean(axis=(0, 1))
            mask[:, :, ch_frac >= float(chan_extend_frac)] = True
        out_p = od / f"spw{s}_{mask_label}.npy"
        np.save(out_p, mask)
        paths[s] = out_p
    return paths


__all__ = [
    "COHERENCE_FLOOR",
    "as_clusterer",
    "as_sample",
    "cluster_links",
    "continuum_reference",
    "fit_leiden_clusterer",
    "labels_to_masks",
    "load_clusterer",
    "load_sample",
    "name_clusters",
    "physical_blocks",
    "project_latents",
    "propagate_rfi_by_graph",
    "sample_latents",
    "save_clusterer",
    "save_sample",
    "shortest_half",
    "shortest_half_interval",
    "median_line_fit",
]
