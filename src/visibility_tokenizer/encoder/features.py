"""Scale- and delay-invariant per-polarisation visibility token features.

Each visibility sample ``V[m, p, c]`` (complex, shape ``(m, npol, nchan)``) is
encoded into a 3-vector ``(amp_feat, cos(dphi), sin(dphi))`` of ``float32``:

1. **Amplitude feature** (selectable via ``mode``):
   - ``mode="global_sigma"``: ``asinh(|V| / sigma)``
   - ``mode="continuum_ratio"``: ``asinh(|V| / ref)`` where ``ref`` is estimated
     by :func:`continuum_ref` (Rayleigh-gated ``Q_0.25`` of finite nonzero
     ``|V|``, with a ``min_coherent_frac`` guard so a tiny coherent-RFI-only
     subset on a low-flux thermal-noise target cannot hijack ``ref``).

2. **Unit-phasor adjacent-channel phase step** ``(cos(dphi), sin(dphi))``:
   ``u[..., 1:] * conj(u[..., :-1])`` where ``u = V / |V|``, avoiding ``atan2``
   branch cuts and overflow/underflow at extreme amplitudes. Exact zeros map
   strictly to ``(0.0, 0.0, 0.0)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

MAD_TO_SIGMA: float = 1.4826
SIGMA_FLOOR: float = 1e-12
CONTINUUM_QUANTILE: float = 0.25
COHERENCE_P_VALUE: float = 1e-3
MIN_COHERENT_FRAC: float = 0.02
AMP_MODES: tuple[str, ...] = ("global_sigma", "continuum_ratio")


def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _as_numpy_list(
    V: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor],
) -> list[np.ndarray]:
    if isinstance(V, (np.ndarray, torch.Tensor)):
        return [_to_numpy(V)]
    return [_to_numpy(item) for item in V]


def _array_noise(arr: np.ndarray) -> float | None:
    if arr.ndim == 0 or arr.shape[-1] < 2:
        return None
    a = arr[..., 1:]
    b = arr[..., :-1]
    ok = (a != 0) & (b != 0) & np.isfinite(a) & np.isfinite(b)
    if not np.any(ok):
        return None
    d = (a - b)[ok]
    x = np.concatenate([d.real, d.imag]).astype(np.float64, copy=False)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return float(max(MAD_TO_SIGMA * mad / np.sqrt(2.0), SIGMA_FLOOR))


def robust_noise(
    V: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor],
) -> float:
    """Per-component thermal noise from neighbouring-channel complex differences.

    Pairs touching an exact-zero (``0 + 0j``) or non-finite visibility are
    dropped. When given a sequence (e.g. multiple SPWs or chunks), returns the
    median across items with valid adjacent pairs.
    """
    if isinstance(V, (np.ndarray, torch.Tensor)):
        sig = _array_noise(_to_numpy(V))
        return 1.0 if sig is None else sig

    sigmas: list[float] = []
    for item in V:
        sig = _array_noise(_to_numpy(item))
        if sig is not None:
            sigmas.append(sig)
    if not sigmas:
        return 1.0
    return float(np.median(sigmas))


def _coherent_mask(arr: np.ndarray, p_value: float = COHERENCE_P_VALUE) -> np.ndarray | None:
    """Return boolean mask over ``arr.shape[:-1]`` of phase-coherent spectra.

    Uses the Rayleigh test on adjacent-channel unit-phasor steps:
    ``R = |sum_c (u[c+1] * conj(u[c]))| / n_ok`` with threshold
    ``sqrt(-ln(p_value) / n_ok)``. Returns ``None`` if ``nchan < 2``.
    """
    if arr.ndim == 0 or arr.shape[-1] < 2:
        return None
    re = arr.real.astype(np.float64, copy=False)
    im = arr.imag.astype(np.float64, copy=False)
    amp = np.hypot(re, im)
    nz = (amp > 0.0) & np.isfinite(amp) & np.isfinite(re) & np.isfinite(im)
    safe_amp = np.where(nz, amp, 1.0)
    ur = np.where(nz, re / safe_amp, 0.0)
    ui = np.where(nz, im / safe_amp, 0.0)

    step_ok = nz[..., 1:] & nz[..., :-1]
    cs = np.where(step_ok, ur[..., 1:] * ur[..., :-1] + ui[..., 1:] * ui[..., :-1], 0.0)
    sn = np.where(step_ok, ui[..., 1:] * ur[..., :-1] - ur[..., 1:] * ui[..., :-1], 0.0)

    n_ok = step_ok.sum(axis=-1)
    denom = np.maximum(n_ok, 1)
    r_len = np.hypot(cs.sum(axis=-1), sn.sum(axis=-1)) / denom
    thresh = np.sqrt(-np.log(p_value) / denom)
    return (n_ok >= 1) & (r_len > thresh)


def continuum_ref(
    V: np.ndarray | torch.Tensor | Sequence[np.ndarray | torch.Tensor],
    quantile: float = CONTINUUM_QUANTILE,
    min_coherent_frac: float = MIN_COHERENT_FRAC,
) -> float:
    """Robust continuum amplitude reference from coherent nonzero visibilities.

    When ``nchan >= 2``, filters candidate ``(..., nchan)`` spectra with the
    scale-invariant, delay-invariant Rayleigh phase-coherence test
    (``p = 1e-3``) to exclude uncorrelated dead-antenna / slewing thermal
    noise, then returns the ``quantile``-th quantile (default ``0.25``) of
    finite nonzero ``|V|`` across the surviving coherent spectra.

    Guards against low-flux targets where a tiny coherent-RFI-only subset
    (``< min_coherent_frac`` of valid spectra, default ``2%``) would otherwise
    hijack ``r_ref``: when fewer than ``min_coherent_frac`` of non-empty
    spectra pass the Rayleigh gate, falls back to all finite nonzero ``|V|``.

    Returns:
        Positive float ``ref``. Returns ``1.0`` if no finite nonzero samples
        exist. Floors at ``SIGMA_FLOOR = 1e-12``.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile!r}")
    if not (0.0 <= min_coherent_frac <= 1.0):
        raise ValueError(
            f"min_coherent_frac must be in [0, 1], got {min_coherent_frac!r}"
        )

    arrays = _as_numpy_list(V)
    coh_amps: list[np.ndarray] = []
    all_amps: list[np.ndarray] = []
    n_valid_spectra = 0
    n_coh_spectra = 0

    for arr in arrays:
        if arr.size == 0:
            continue
        amp = np.abs(arr).astype(np.float64, copy=False)
        ok = (amp > 0.0) & np.isfinite(amp)
        if not np.any(ok):
            continue
        all_amps.append(amp[ok])
        valid_spec = ok.any(axis=-1)
        n_valid_spectra += int(valid_spec.sum())
        coh = _coherent_mask(arr)
        if coh is not None and np.any(coh):
            n_coh_spectra += int(coh.sum())
            amp_c = amp[coh]
            ok_c = ok[coh]
            if np.any(ok_c):
                coh_amps.append(amp_c[ok_c])

    coh_frac = (
        float(n_coh_spectra) / float(n_valid_spectra)
        if n_valid_spectra > 0
        else 0.0
    )
    use_coh = bool(coh_amps) and (coh_frac >= min_coherent_frac)
    chosen = coh_amps if use_coh else all_amps
    if not chosen:
        return 1.0
    pooled = chosen[0] if len(chosen) == 1 else np.concatenate(chosen)
    q_val = float(np.quantile(pooled, quantile))
    return float(max(q_val, SIGMA_FLOOR))


def encode_pol_tokens(
    V: torch.Tensor | np.ndarray,
    sigma: float,
    mode: str = "global_sigma",
    ref: float | None = None,
) -> torch.Tensor:
    """Encode complex visibilities ``(m, npol, nchan)`` to ``(m, npol, nchan, 3)``.

    Returns:
        Contiguous ``torch.float32`` tensor of shape ``(m, npol, nchan, 3)``
        holding ``(amp_feat, cos(dphi), sin(dphi))``. Exact-zero pixels
        ``V == 0`` map strictly to ``(0.0, 0.0, 0.0)``.
    """
    if mode not in AMP_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {AMP_MODES}")
    if not (np.isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"sigma must be positive and finite, got {sigma!r}")

    if isinstance(V, torch.Tensor):
        t = V
    else:
        arr = np.asarray(V)
        if not arr.flags.writeable:
            arr = arr.copy()
        t = torch.as_tensor(arr)

    if t.ndim != 3:
        raise ValueError(f"V must be 3D (m, npol, nchan), got shape {tuple(t.shape)}")
    if not t.is_complex():
        raise ValueError(f"V must be complex, got dtype {t.dtype}")

    m, npol, nchan = t.shape
    if m == 0 or npol == 0 or nchan == 0:
        return torch.empty((m, npol, nchan, 3), dtype=torch.float32, device=t.device)

    nz = (t.real != 0) | (t.imag != 0)
    abs_v = t.abs()
    nz = nz & (abs_v > 0)

    if mode == "global_sigma":
        scale = float(sigma)
    else:
        if ref is None:
            scale = continuum_ref(t)
        else:
            if not (np.isfinite(ref) and ref > 0.0):
                raise ValueError(f"ref must be positive and finite, got {ref!r}")
            scale = float(ref)

    zero_f = torch.zeros_like(abs_v)
    amp = torch.where(nz, torch.asinh(abs_v / scale), zero_f)

    if nchan > 1:
        safe_abs = torch.where(nz, abs_v, torch.ones_like(abs_v))
        ur = torch.where(nz, t.real / safe_abs, zero_f)
        ui = torch.where(nz, t.imag / safe_abs, zero_f)
        cs_step = ur[..., 1:] * ur[..., :-1] + ui[..., 1:] * ui[..., :-1]
        sn_step = ui[..., 1:] * ur[..., :-1] - ur[..., 1:] * ui[..., :-1]
        step_ok = nz[..., 1:] & nz[..., :-1]
        z_step = torch.zeros_like(cs_step)
        cs_step = torch.where(step_ok, cs_step, z_step)
        sn_step = torch.where(step_ok, sn_step, z_step)
        cs = torch.cat([cs_step, cs_step[..., -1:]], dim=-1)
        sn = torch.cat([sn_step, sn_step[..., -1:]], dim=-1)
        cs = torch.where(nz, cs, zero_f)
        sn = torch.where(nz, sn, zero_f)
    else:
        cs = zero_f
        sn = zero_f

    return torch.stack([amp, cs, sn], dim=-1).float().contiguous()


__all__ = [
    "AMP_MODES",
    "COHERENCE_P_VALUE",
    "CONTINUUM_QUANTILE",
    "MAD_TO_SIGMA",
    "MIN_COHERENT_FRAC",
    "SIGMA_FLOOR",
    "continuum_ref",
    "encode_pol_tokens",
    "robust_noise",
]
