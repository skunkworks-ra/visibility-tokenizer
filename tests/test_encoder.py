"""Tier 1 unit tests for visibility_tokenizer.encoder (features, chunking, model, dataset)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from visibility_tokenizer.encoder.chunking import (
    chunk_spw_slices,
    chunk_vis,
    is_descending_freq,
    unchunk_mask,
)
from visibility_tokenizer.encoder.dataset import (
    V2VisDataset,
    collate_v2_pixels,
    pack_matching_groups,
    v2_pixel_batches,
)
from visibility_tokenizer.encoder.features import (
    continuum_ref,
    encode_pol_tokens,
    robust_noise,
)
from visibility_tokenizer.encoder.model import (
    V2ModelConfig,
    V2PixelTransformer,
    load_bundle,
    save_bundle,
)

FROZEN_BUNDLE = Path(__file__).resolve().parents[1] / "model"


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def test_encode_pol_tokens_exact_zeros_and_scale_invariance() -> None:
    rng = np.random.default_rng(0)
    nchan = 32
    # Coherent continuum with linear delay phi(c) = 0.4 * c
    ch = np.arange(nchan, dtype=np.float64)
    V = (2.5 * np.exp(1j * (0.3 + 0.4 * ch))[None, None, :] + 0.02 * (
        rng.standard_normal((8, 2, nchan)) + 1j * rng.standard_normal((8, 2, nchan))
    )).astype(np.complex64)
    V[0, 0, 5] = 0.0 + 0.0j

    r1 = continuum_ref(V)
    r2 = continuum_ref(10.0 * V)
    assert r2 == pytest.approx(10.0 * r1, rel=1e-5)

    x1 = encode_pol_tokens(V, sigma=1.0, mode="continuum_ratio", ref=r1)
    x2 = encode_pol_tokens(10.0 * V, sigma=1.0, mode="continuum_ratio", ref=r2)
    assert x1.shape == (8, 2, nchan, 3)
    assert torch.allclose(x1, x2, atol=1e-5)
    # Exact zero maps strictly to (0, 0, 0)
    assert torch.equal(x1[0, 0, 5], torch.zeros(3))


def test_continuum_ref_delay_invariance() -> None:
    rng = np.random.default_rng(1)
    nchan = 64
    ch = np.arange(nchan, dtype=np.float64)
    base = 5.0 * np.ones((20, 2, nchan), dtype=np.complex128) + 0.05 * (
        rng.standard_normal((20, 2, nchan)) + 1j * rng.standard_normal((20, 2, nchan))
    )
    delayed = base * np.exp(1j * 1.1 * ch)[None, None, :]
    r_base = continuum_ref(base)
    r_del = continuum_ref(delayed)
    assert r_del == pytest.approx(r_base, rel=1e-5)
    assert r_del == pytest.approx(5.0, rel=0.05)


def test_continuum_ref_low_flux_coherent_rfi_hijack_guard() -> None:
    """On a low-flux thermal-noise target, <2% bright coherent RFI spectra must
    NOT hijack r_ref via the Rayleigh gate."""
    rng = np.random.default_rng(42)
    n_spec, nchan = 200, 64
    # 99% pure thermal noise with |V| ~ 1.0
    V = (rng.standard_normal((n_spec, 1, nchan)) + 1j * rng.standard_normal((n_spec, 1, nchan))) / np.sqrt(2.0)
    # 1% (2 spectra out of 200) bright coherent RFI at 1000x
    V[:2, 0, :] = 1000.0 + 0.0j

    r_guarded = continuum_ref(V, min_coherent_frac=0.02)
    r_unguarded = continuum_ref(V, min_coherent_frac=0.0)
    assert r_unguarded > 500.0
    assert 0.3 < r_guarded < 2.0


def test_continuum_ref_calibrator_with_dead_antennas() -> None:
    """When >=2% of spectra are coherent sky (e.g. calibrator with 50% dead
    thermal-noise antennas), Rayleigh gate still excludes dead antennas."""
    rng = np.random.default_rng(7)
    n_spec, nchan = 40, 64
    V = np.empty((n_spec, 1, nchan), dtype=np.complex64)
    # 50% dead antennas at 0.05
    V[:20] = 0.05 * (rng.standard_normal((20, 1, nchan)) + 1j * rng.standard_normal((20, 1, nchan)))
    # 50% coherent calibrator at 10.0
    V[20:] = 10.0 + 0.05 * (rng.standard_normal((20, 1, nchan)) + 1j * rng.standard_normal((20, 1, nchan)))
    r = continuum_ref(V)
    assert r == pytest.approx(10.0, rel=0.05)


def test_robust_noise_estimate() -> None:
    rng = np.random.default_rng(3)
    sigma = 0.25
    V = (sigma * (rng.standard_normal((50, 2, 64)) + 1j * rng.standard_normal((50, 2, 64)))).astype(
        np.complex64
    )
    est = robust_noise(V)
    assert est == pytest.approx(sigma, rel=0.1)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def test_chunk_vis_and_unchunk_mask_roundtrip_descending_shuffled() -> None:
    rng = np.random.default_rng(11)
    V = (rng.standard_normal((6, 2, 135)) + 1j * rng.standard_normal((6, 2, 135))).astype(
        np.complex64
    )
    cf = np.linspace(2.0e9, 1.0e9, 135)
    assert is_descending_freq(cf)

    chunks = chunk_vis(V, chan_freq=cf, chunk_size=64)
    assert [c.chan_slice for c in chunks] == chunk_spw_slices(135, 64)
    assert all(c.descending for c in chunks)

    truth_mask = rng.random((6, 2, 135)) > 0.7
    # Shuffle chunk presentation order
    order = [2, 0, 1]
    stitched = unchunk_mask(
        [truth_mask[:, :, chunks[i].chan_slice] for i in order],
        [chunks[i].chan_slice for i in order],
        nchan=135,
    )
    assert np.array_equal(stitched, truth_mask)


# ---------------------------------------------------------------------------
# Model & Frozen Safetensors Bundle Compatibility
# ---------------------------------------------------------------------------


def _make_synthetic_native_dir(root: Path, *, n_spw: int = 2, nchan: int = 64, n_times: int = 6) -> Path:
    rng = np.random.default_rng(0)
    nd = root / "native"
    nd.mkdir(parents=True, exist_ok=True)
    pairs = [(0, 1), (0, 2), (1, 2)]
    nb = len(pairs)
    nrow = n_times * nb
    a1 = np.tile([p[0] for p in pairs], n_times).astype(np.int64)
    a2 = np.tile([p[1] for p in pairs], n_times).astype(np.int64)
    times = np.repeat(np.arange(n_times, dtype=np.float64) * 2.0 + 1000.0, nb)
    t_scan = (times - times[0]).astype(np.float32)
    scan = np.ones(nrow, dtype=np.int64)
    uvw = rng.uniform(50.0, 500.0, size=(nrow, 3))
    el = np.full((nrow, 2), 0.8, dtype=np.float32)

    for s in range(n_spw):
        V = (1.0 + 0.05 * (rng.standard_normal((nrow, 2, nchan)) + 1j * rng.standard_normal((nrow, 2, nchan)))).astype(
            np.complex64
        )
        np.save(nd / f"spw{s}_vis.npy", V)
        cf = np.linspace((1.0 + 0.1 * s) * 1e9, (1.06 + 0.1 * s) * 1e9, nchan)
        np.savez(
            nd / f"spw{s}_meta.npz",
            chan_freq=cf,
            ant1=a1,
            ant2=a2,
            scan=scan,
            time=times,
            t_scan=t_scan,
            el=el,
            uvw=uvw,
            bbc=np.int64(0),
            ant_diameter=np.array([25.0, 25.0, 25.0]),
        )
    return nd


def test_bundle_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = V2ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_dim=64,
        enc_dim=16,
        dec_dim=16,
        latent_dim=8,
        chunk_size=32,
        grad_ckpt=False,
    )
    model = V2PixelTransformer(cfg).eval()
    bdir = save_bundle(model, cfg, tmp_path / "bundle", meta={"test": True})
    loaded, cfg2, meta = load_bundle(bdir, device="cpu")
    assert cfg2 == cfg
    assert meta["test"] is True
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])


def test_frozen_v2_run1_bundle_exact_safetensors_compat(tmp_path: Path) -> None:
    if not FROZEN_BUNDLE.exists():
        pytest.skip(f"frozen bundle not found at {FROZEN_BUNDLE}")
    model, cfg, meta = load_bundle(FROZEN_BUNDLE, device="cpu")
    assert cfg.latent_dim == 16
    assert cfg.chunk_size == 64
    assert cfg.amp_mode == "continuum_ratio"
    assert meta["source"] == str(FROZEN_BUNDLE)

    nd = _make_synthetic_native_dir(tmp_path, n_spw=2, nchan=64, n_times=5)
    ds = V2VisDataset(nd, chunk_size=cfg.chunk_size, time_window=5, spw_context=cfg.spw_context)
    batch = collate_v2_pixels(ds, [0], device="cpu")
    with torch.no_grad():
        mu, logv, h = model.forward_batch(batch, torch.zeros_like(batch.ok))
    assert h.shape[-1] == 16
    assert torch.isfinite(h).all()
    assert torch.isfinite(mu).all()
    assert logv is not None and torch.isfinite(logv).all()


def test_dataset_pack_matching_groups_batches_b_gt_1(tmp_path: Path) -> None:
    nd = _make_synthetic_native_dir(tmp_path, n_spw=2, nchan=128, n_times=10)
    ds = V2VisDataset(nd, chunk_size=64, time_window=5, group_by_chunk=True, spw_context=True)
    # 2 SPWs * 2 chunks * 2 time windows = 8 identical-shape groups
    assert ds.n_groups == 8
    packed = pack_matching_groups(ds, max_batch_groups=4)
    assert len(packed) == 2
    assert all(len(b) == 4 for b in packed)

    batches = list(v2_pixel_batches(ds, packed, device="cpu"))
    assert len(batches) == 2
    assert batches[0].x.shape[0] == 4
