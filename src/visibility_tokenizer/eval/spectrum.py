"""Pure-NumPy SPW-matched edge trimming, calibrated-spectrum metrics, and
bandpass smoothness residuals.

Zero CASA, matplotlib, viz, encoder, or flagger imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SPECTRA_META_KEYS: frozenset[str] = frozenset(
    {
        "freq",
        "uncorrected",
        "antenna_names",
        "model",
        "spw_nchan",
        "dd_ids",
        "spw_ids",
    }
)


def edge_mask(
    n_total: int,
    trim_edge: int | None = 8,
    *,
    spw_nchan: Sequence[int] | np.ndarray | None = None,
    edge_trim_frac: float | None = None,
) -> np.ndarray:
    """Boolean mask marking edge channels at both ends of every SPW.

    Supports variable-`nchan` SPWs (e.g. MeerKAT COSMOS `16x59/63`) via the
    per-SPW `spw_nchan` array. If `spw_nchan` is omitted, treats all `n_total`
    channels as a single SPW.

    When `trim_edge` is an integer, trims `min(trim_edge, w)` channels from
    each edge of an SPW of width `w`. When `trim_edge is None` and
    `edge_trim_frac` is given (in `[0, 0.5)`), trims `int(round(w * edge_trim_frac))`
    from each edge of each SPW.
    """
    n = int(n_total)
    if n < 0:
        raise ValueError(f"n_total must be >= 0, got {n_total}")
    edge = np.zeros(n, dtype=bool)
    if n == 0:
        return edge

    if spw_nchan is not None:
        widths = [int(w) for w in np.asarray(spw_nchan).ravel()]
        if any(w < 0 for w in widths):
            raise ValueError(f"spw_nchan entries must be >= 0, got {widths}")
        if sum(widths) != n:
            raise ValueError(
                f"sum(spw_nchan)={sum(widths)} does not match channel count {n}"
            )
    else:
        widths = [n]

    if trim_edge is not None:
        te = int(trim_edge)
        if te <= 0:
            return edge
        offset = 0
        for w in widths:
            if w > 0:
                k = min(te, w)
                edge[offset : offset + k] = True
                edge[offset + w - k : offset + w] = True
            offset += w
        return edge

    if edge_trim_frac is not None:
        frac = float(edge_trim_frac)
        if not (0.0 <= frac < 0.5):
            raise ValueError(f"edge_trim_frac must be in [0, 0.5), got {edge_trim_frac}")
        if frac == 0.0:
            return edge
        offset = 0
        for w in widths:
            if w > 0:
                k = min(int(round(w * frac)), w // 2)
                if k > 0:
                    edge[offset : offset + k] = True
                    edge[offset + w - k : offset + w] = True
            offset += w
        return edge

    return edge


def compute_ratio_metrics(
    corrected: np.ndarray,
    model: np.ndarray,
    *,
    edge: np.ndarray | None = None,
    freq_ghz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute `|CORRECTED| / |MODEL|` summary metrics over valid non-edge channels."""
    corr_arr = np.asarray(corrected, dtype=np.float64).ravel()
    mod_arr = np.asarray(model, dtype=np.float64).ravel()
    if corr_arr.shape != mod_arr.shape:
        raise ValueError(
            f"corrected shape {corr_arr.shape} != model shape {mod_arr.shape}"
        )
    n_total = int(corr_arr.size)
    if edge is not None:
        e = np.asarray(edge, dtype=bool).ravel()
        if e.shape != corr_arr.shape:
            raise ValueError(f"edge shape {e.shape} != corrected shape {corr_arr.shape}")
    else:
        e = np.zeros(n_total, dtype=bool)

    valid = (~e) & np.isfinite(corr_arr) & np.isfinite(mod_arr) & (mod_arr > 0.0)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {
            "n_valid_channels": 0,
            "n_total_channels": int((~e).sum()),
            "ratio_median": float("nan"),
            "ratio_mad": float("nan"),
            "ratio_p01": float("nan"),
            "ratio_p99": float("nan"),
            "ratio_min": float("nan"),
            "ratio_max": float("nan"),
            "ratio_furthest": float("nan"),
            "furthest_dev": float("nan"),
            "worst_freq_ghz": float("nan"),
        }

    ok_idx = np.flatnonzero(valid)
    r = corr_arr[ok_idx] / mod_arr[ok_idx]
    med = float(np.median(r))
    mad = float(1.4826 * np.median(np.abs(r - med)))
    p01, p99 = (float(x) for x in np.percentile(r, [1.0, 99.0]))
    devs = np.abs(r - 1.0)
    iw_local = int(np.argmax(devs))
    iw_global = int(ok_idx[iw_local])

    worst_freq = float("nan")
    if freq_ghz is not None:
        f_arr = np.asarray(freq_ghz, dtype=np.float64).ravel()
        if f_arr.shape == corr_arr.shape:
            worst_freq = float(f_arr[iw_global])

    return {
        "n_valid_channels": n_valid,
        "n_total_channels": int((~e).sum()),
        "ratio_median": med,
        "ratio_mad": mad,
        "ratio_p01": p01,
        "ratio_p99": p99,
        "ratio_min": float(np.min(r)),
        "ratio_max": float(np.max(r)),
        "ratio_furthest": float(r[iw_local]),
        "furthest_dev": float(devs[iw_local]),
        "worst_freq_ghz": worst_freq,
    }


def bandpass_smoothness_rms(
    bp_gains: np.ndarray,
    *,
    flagged: np.ndarray | None = None,
    channel_select: np.ndarray | None = None,
) -> float:
    """Normalized 2nd-difference RMS of bandpass amplitude `|B(nu)|` along the
    last (channel) axis.

    For each unflagged interior channel triplet `(i-1, i, i+1)` where center
    channel `i` is in `channel_select` (when given), computes:
        `d2[i] = (amp[i+1] - 2*amp[i] + amp[i-1]) / (sqrt(6) * med_amp)`
    Dividing by `sqrt(6)` normalizes the operator so white Gaussian amplitude
    noise of fractional standard deviation `sigma` yields RMS `~= sigma`, while
    a linear slope yields `0`. A sharp RFI bump absorbed into `B(nu)` produces
    a large residual.

    Returns `nan` if fewer than 1 valid triplet exists.
    """
    arr = np.asarray(bp_gains)
    if arr.ndim == 0 or arr.shape[-1] < 3:
        return float("nan")
    amp = np.abs(arr).astype(np.float64, copy=False)
    nchan = amp.shape[-1]
    amp_2d = amp.reshape(-1, nchan)

    if flagged is not None:
        fl = np.asarray(flagged, dtype=bool)
        if fl.shape != arr.shape:
            raise ValueError(f"flagged shape {fl.shape} != bp_gains shape {arr.shape}")
        valid_2d = (~fl.reshape(-1, nchan)) & np.isfinite(amp_2d) & (amp_2d > 0.0)
    else:
        valid_2d = np.isfinite(amp_2d) & (amp_2d > 0.0)

    if channel_select is not None:
        sel = np.asarray(channel_select, dtype=bool).ravel()
        if sel.shape != (nchan,):
            raise ValueError(f"channel_select shape {sel.shape} != ({nchan},)")
    else:
        sel = np.ones(nchan, dtype=bool)

    residuals: list[np.ndarray] = []
    inv_sqrt6 = 1.0 / np.sqrt(6.0)
    for row_idx in range(amp_2d.shape[0]):
        a = amp_2d[row_idx]
        v = valid_2d[row_idx]
        if v.sum() < 3:
            continue
        med = float(np.median(a[v]))
        if not np.isfinite(med) or med <= 0.0:
            continue
        trip_ok = v[:-2] & v[1:-1] & v[2:] & sel[1:-1]
        if not trip_ok.any():
            continue
        d2 = (a[2:] - 2.0 * a[1:-1] + a[:-2])[trip_ok] * (inv_sqrt6 / med)
        residuals.append(d2)

    if not residuals:
        return float("nan")
    all_d2 = np.concatenate(residuals)
    return float(np.sqrt(np.mean(all_d2 ** 2)))


def spectrum_metrics(
    spectra_npz: str | Path | Mapping[str, np.ndarray],
    trim_edge: int | None = 8,
    *,
    spw_nchan: Sequence[int] | np.ndarray | None = None,
    edge_trim_frac: float | None = None,
    windows: Sequence[tuple[float, float]] | None = None,
    continuum: tuple[float, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-mask calibrated-spectrum metrics from `spectra.npz` or a mapping.

    Automatically reads `spw_nchan` from `spectra_npz` when not explicitly passed,
    supporting variable-`nchan` SPWs (e.g. MeerKAT COSMOS `16x59/63`).
    """
    close_after = False
    if isinstance(spectra_npz, (str, Path)):
        z_obj: Any = np.load(spectra_npz, allow_pickle=False)
        close_after = True
        keys = list(z_obj.files)
    else:
        z_obj = spectra_npz
        keys = list(z_obj.keys())

    try:
        freq = np.asarray(z_obj["freq"], dtype=np.float64).ravel()
        widths = (
            np.asarray(spw_nchan, dtype=np.int64).ravel()
            if spw_nchan is not None
            else (
                np.asarray(z_obj["spw_nchan"], dtype=np.int64).ravel()
                if "spw_nchan" in keys
                else None
            )
        )
        edge = edge_mask(
            freq.size,
            trim_edge=trim_edge,
            spw_nchan=widths,
            edge_trim_frac=edge_trim_frac,
        )
        model = (
            np.asarray(z_obj["model"], dtype=np.float64).ravel()
            if "model" in keys and z_obj["model"] is not None
            else None
        )
        if model is not None and model.shape != freq.shape:
            raise ValueError(
                f"model shape {model.shape} does not match freq shape {freq.shape}"
            )

        masks = [k for k in keys if k not in _SPECTRA_META_KEYS and "_ant_" not in k]
        cont_sel = None
        if continuum is not None:
            c_lo, c_hi = float(continuum[0]), float(continuum[1])
            cont_sel = (freq >= c_lo) & (freq < c_hi) & ~edge

        out: dict[str, dict[str, Any]] = {}
        for mask_name in masks:
            v = np.asarray(z_obj[mask_name], dtype=np.float64).ravel().copy()
            if v.shape != freq.shape:
                raise ValueError(
                    f"mask {mask_name!r} shape {v.shape} does not match freq shape {freq.shape}"
                )
            v_trim = v.copy()
            v_trim[edge] = np.nan
            fin = np.isfinite(v_trim)
            n_valid = int(fin.sum())
            if n_valid > 0:
                fin_idx = np.flatnonzero(fin)
                ipk = int(fin_idx[int(np.argmax(v_trim[fin_idx]))])
                overall_peak = float(v_trim[ipk])
                overall_peak_freq = float(freq[ipk])
                med_jy = float(np.median(v_trim[fin_idx]))
            else:
                overall_peak = float("nan")
                overall_peak_freq = float("nan")
                med_jy = float("nan")

            entry: dict[str, Any] = {
                "n_valid": n_valid,
                "n_total": int((~edge).sum()),
                "median_jy": med_jy,
                "overall_peak": overall_peak,
                "overall_peak_freq_ghz": overall_peak_freq,
            }

            if model is not None:
                rm = compute_ratio_metrics(v, model, edge=edge, freq_ghz=freq)
                entry.update(rm)
                entry["ratio_furthest_freq_ghz"] = rm["worst_freq_ghz"]

            if cont_sel is not None and cont_sel.any():
                cvals = v_trim[cont_sel]
                cfin = cvals[np.isfinite(cvals)]
                cont_med = float(np.median(cfin)) if cfin.size > 0 else float("nan")
                entry["continuum_median"] = cont_med
            else:
                cont_med = float("nan")

            if windows is not None:
                win_dict: dict[str, dict[str, float]] = {}
                for lo, hi in windows:
                    sel = (freq >= float(lo)) & (freq < float(hi)) & ~edge
                    wvals = v_trim[sel]
                    wfin = wvals[np.isfinite(wvals)]
                    w_peak = float(np.max(wfin)) if wfin.size > 0 else float("nan")
                    w_med = float(np.median(wfin)) if wfin.size > 0 else float("nan")
                    poc = (
                        float(w_peak / cont_med)
                        if np.isfinite(w_peak) and np.isfinite(cont_med) and cont_med > 0.0
                        else float("nan")
                    )
                    win_dict[f"{float(lo):.3f}:{float(hi):.3f}"] = {
                        "peak": w_peak,
                        "median": w_med,
                        "peak_over_continuum": poc,
                    }
                entry["windows"] = win_dict

            out[mask_name] = entry
        return out
    finally:
        if close_after:
            z_obj.close()


__all__ = [
    "bandpass_smoothness_rms",
    "compute_ratio_metrics",
    "edge_mask",
    "spectrum_metrics",
]
