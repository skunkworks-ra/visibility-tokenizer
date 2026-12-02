"""Tier 1 unit tests for visibility_tokenizer.flagger (cluster, regime, head)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from visibility_tokenizer.contracts import FlaggerConfig
from visibility_tokenizer.encoder.model import V2ModelConfig, V2PixelTransformer
from visibility_tokenizer.flagger.cluster import (
    load_clusterer,
    name_clusters,
    propagate_rfi_by_graph,
    save_clusterer,
)
from visibility_tokenizer.flagger.head import (
    V2HeadConfig,
    V2LabelHead,
    load_label_head,
    train_perfield_1ant_head,
    write_head_masks,
)
from visibility_tokenizer.flagger.regime import (
    compute_delay_centered_cos,
    detect_bad_ant_pols,
    detect_regime,
    incoherent_only_cluster_ids,
    select_ref_ant,
)


# ---------------------------------------------------------------------------
# Structured Cluster Tags & Graph Closure
# ---------------------------------------------------------------------------


def test_name_clusters_structured_tags_and_graph_closure(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n_good = 400
    n_rfi = 100
    n_bridge = 80
    n_incoh = 100
    n_tot = n_good + n_rfi + n_bridge + n_incoh

    lab = np.concatenate([
        np.zeros(n_good, dtype=np.int16),
        np.ones(n_rfi, dtype=np.int16),
        np.full(n_bridge, 2, dtype=np.int16),
        np.full(n_incoh, 3, dtype=np.int16),
    ])
    amp = np.concatenate([
        rng.normal(0.88, 0.03, n_good),
        rng.normal(3.50, 0.10, n_rfi),
        rng.normal(0.88, 0.03, n_bridge),
        rng.normal(0.88, 0.03, n_incoh),
    ])
    zero = np.zeros(n_tot, dtype=bool)
    spw = rng.integers(0, 4, size=n_tot)
    chan = rng.integers(0, 64, size=n_tot)
    freq = 1.0 + 0.1 * spw + 0.001 * chan
    ant1 = rng.integers(0, 5, size=n_tot)
    ant2 = (ant1 + rng.integers(1, 5, size=n_tot)) % 6

    phase_step = np.zeros((n_tot, 2), dtype=np.float32)
    phase_step[:, 0] = 1.0
    ang = rng.uniform(-np.pi, np.pi, size=n_incoh)
    phase_step[-n_incoh:, 0] = np.cos(ang)
    phase_step[-n_incoh:, 1] = np.sin(ang)

    names, reasons, tags = name_clusters(
        lab, amp, zero, spw, chan, freq, ant1, ant2, phase_step=phase_step
    )
    assert tags[0] == {"good"}
    assert "RFI" in tags[1]
    assert tags[2] == {"good"}
    assert tags[3] == {"incoherent"}

    # Connect bridge cluster 2 predominantly to RFI cluster 1
    links = np.zeros((4, 4), dtype=np.int64)
    links[2, 1] = links[1, 2] = 50
    links[2, 0] = links[0, 2] = 10
    names2, reasons2, tags2 = propagate_rfi_by_graph(names, reasons, tags, links)
    assert tags2[2] == {"RFI"}
    assert names2[2] == "RFI"
    assert tags2[3] == {"incoherent"}

    # Round-trip save/load preserves structured tags
    cl = {"names": names2, "reasons": reasons2, "tags": tags2, "good_ids": [0]}
    p = save_clusterer(cl, tmp_path / "cl.npz")
    cl_loaded = load_clusterer(p)
    assert cl_loaded["tags"] == tags2
    assert incoherent_only_cluster_ids(cl_loaded) == (3,)


# ---------------------------------------------------------------------------
# Delay-Invariant Regime Detection & Healthy ref_ant Selection
# ---------------------------------------------------------------------------


def _make_synthetic_sample(
    *,
    coherent: bool,
    delay_rad: float = 0.0,
    n_good: int = 1200,
    n_rfi: int = 300,
    n_ants: int = 6,
    bad_ant: int | None = None,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    rng = np.random.default_rng(seed)
    n_bad_ant = 300 if bad_ant is not None else 0
    n_tot = n_good + n_rfi + n_bad_ant

    h = np.zeros((n_tot, 16), dtype=np.float32)
    h[:n_good] = rng.normal(1.0, 0.2, size=(n_good, 16))
    h[n_good : n_good + n_rfi] = rng.normal(-3.0, 0.2, size=(n_rfi, 16))
    if n_bad_ant:
        h[n_good + n_rfi :] = rng.normal(5.0, 0.2, size=(n_bad_ant, 16))

    x = np.zeros((n_tot, 3), dtype=np.float32)
    x[:n_good, 0] = rng.normal(0.88, 0.05, size=n_good).clip(0.1)
    if coherent:
        phi = delay_rad + rng.normal(0.0, 0.03, size=n_good)
    else:
        phi = rng.uniform(-np.pi, np.pi, size=n_good)
    x[:n_good, 1] = np.cos(phi)
    x[:n_good, 2] = np.sin(phi)

    # Coherent bright RFI (even in target mode, tests that h_ctr ignores coherent RFI!)
    x[n_good : n_good + n_rfi, 0] = rng.normal(3.5, 0.2, size=n_rfi)
    rfi_phi = rng.normal(0.0, 0.02, size=n_rfi)
    x[n_good : n_good + n_rfi, 1] = np.cos(rfi_phi)
    x[n_good : n_good + n_rfi, 2] = np.sin(rfi_phi)

    if n_bad_ant:
        x[n_good + n_rfi :, 0] = rng.normal(0.3, 0.05, size=n_bad_ant).clip(0.05)
        bphi = rng.uniform(-np.pi, np.pi, size=n_bad_ant)
        x[n_good + n_rfi :, 1] = np.cos(bphi)
        x[n_good + n_rfi :, 2] = np.sin(bphi)

    # Assign baselines among healthy antennas 0..n_ants-1 (excluding bad_ant for good/rfi)
    healthy = [a for a in range(n_ants) if a != bad_ant]
    a1 = rng.choice(healthy, size=n_tot).astype(np.int64)
    a2 = rng.choice(healthy, size=n_tot).astype(np.int64)
    same = a1 == a2
    a2[same] = (a1[same] + 1) % len(healthy)
    a2[same] = np.array([healthy[i] for i in a2[same]], dtype=np.int64)

    if n_bad_ant and bad_ant is not None:
        # Pair bad_ant only with antenna healthy[-1], NOT healthy[0]
        a1[n_good + n_rfi :] = bad_ant
        a2[n_good + n_rfi :] = healthy[-1]

    spw = rng.integers(0, 2, size=n_tot, dtype=np.int64)
    pol = rng.integers(0, 2, size=n_tot, dtype=np.int64)
    if n_bad_ant:
        pol[n_good + n_rfi :] = 0  # pol 0 fault on bad_ant
    time = np.linspace(1000.0, 1100.0, n_tot, dtype=np.float64)

    lab = np.zeros(n_tot, dtype=np.int16)
    if coherent:
        # cluster 0 = good, cluster 1 = RFI, cluster 2 = antenna fault
        lab[:n_good] = 0
        lab[n_good : n_good + n_rfi] = 1
        tags = {0: {"good"}, 1: {"RFI"}}
        good_ids = [0]
    else:
        # thermal target: clean sky is tagged "incoherent" only!
        lab[:n_good] = 0
        lab[n_good : n_good + n_rfi] = 1
        tags = {0: {"incoherent"}, 1: {"RFI"}}
        good_ids = []

    if n_bad_ant:
        lab[n_good + n_rfi :] = 2
        tags[2] = {"antenna", "faint"}

    sample = {
        "h": h,
        "x": x,
        "ant1": a1,
        "ant2": a2,
        "spw": spw,
        "pol": pol,
        "time": time,
    }
    clusterer = {
        "lab_sample": lab,
        "good_ids": good_ids,
        "tags": tags,
        "names": {k: ", ".join(sorted(v)) for k, v in tags.items()},
        "reasons": {k: ", ".join(sorted(v)) for k, v in tags.items() if v != {"good"}},
    }
    return sample, clusterer


def test_regime_delay_invariant_calibrator_large_delay() -> None:
    """Large uncalibrated delay (dphi = 1.2 rad => raw cos = 0.36 < 0.95) must
    still be detected as coherent calibrator via R_sky >= 0.95."""
    sample, clusterer = _make_synthetic_sample(coherent=True, delay_rad=1.2)
    reg = detect_regime(sample, clusterer, phase_cos_floor=0.95, min_ant_pixels=50)
    assert reg.sky_med_cos < 0.5  # raw cos fails!
    assert reg.sky_resultant > 0.99  # delay-invariant R succeeds!
    assert reg.coherent_sky is True
    assert reg.ref_ant is not None

    cc, _, _ = compute_delay_centered_cos(
        sample["x"], sample["ant1"], sample["ant2"], sample["spw"], sample["pol"],
        ref_mask=clusterer["lab_sample"] == 0,
    )
    assert float(np.median(cc[:1200])) > 0.99


def test_regime_role_given_by_user_overrides_detection() -> None:
    sample, clusterer = _make_synthetic_sample(coherent=True, delay_rad=1.2)
    assert detect_regime(sample, clusterer, min_ant_pixels=50, role="target").coherent_sky is False
    sample, clusterer = _make_synthetic_sample(coherent=False)
    reg = detect_regime(sample, clusterer, min_ant_pixels=50, role="calibrator")
    assert reg.coherent_sky is True
    assert reg.sky_resultant < 0.95  # still measured and reported


def test_regime_thermal_target_merges_incoherent_only() -> None:
    sample, clusterer = _make_synthetic_sample(coherent=False)
    reg = detect_regime(sample, clusterer, phase_cos_floor=0.95, min_ant_pixels=50)
    assert reg.coherent_sky is False
    assert reg.sky_resultant < 0.95
    assert reg.incoherent_only_ids == (0,)
    assert reg.effective_good_ids == (0,)


def test_select_ref_ant_guards() -> None:
    with pytest.raises(ValueError, match="no nonzero pixels"):
        select_ref_ant(
            np.array([0]),
            np.array([1]),
            np.array([False]),
            np.array([0]),
            [0],
            coherent_sky=True,
            centered_cos=np.array([1.0]),
        )


def test_detect_bad_ant_pols_catches_unpaired_bad_antenna() -> None:
    sample, clusterer = _make_synthetic_sample(coherent=True, n_ants=6, bad_ant=5)
    reg = detect_regime(sample, clusterer, min_ant_pixels=50)
    assert reg.ref_ant != 5
    bad = detect_bad_ant_pols(sample, clusterer, reg, min_ant_pol_samples=20)
    assert (5, 0) in bad
    # Healthy antennas must not be flagged
    assert all(a == 5 for a, _ in bad)


# ---------------------------------------------------------------------------
# Head Training, h_ctr Persistence, Batched Inference & Live-Pixel ext75
# ---------------------------------------------------------------------------


def test_train_head_h_ctr_target_mode_and_persistence(tmp_path: Path) -> None:
    """In target mode with bright coherent RFI, h_ctr must come strictly from
    one & effective_good (~+1.0), NOT coherent RFI (~-3.0), and must persist
    inside head.pt without needing sample_latent.npz at load time."""
    sample, clusterer = _make_synthetic_sample(coherent=False, seed=4)
    cfg = FlaggerConfig(hidden_dim=16, seed=0)
    head, summary, reg = train_perfield_1ant_head(
        sample,
        clusterer,
        tmp_path / "head_out",
        config=cfg,
        epochs=10,
        batch_size=256,
        device="cpu",
    )
    assert reg.coherent_sky is False
    assert summary["best_val_macro_f1"] > 0.95
    assert (tmp_path / "head_out" / "head.pt").exists()

    # h_ctr must be near +1.0 (clean sky), NOT -3.0 (coherent RFI)
    h_ctr = head.h_ctr.detach().cpu().numpy()
    assert float(h_ctr.mean()) == pytest.approx(1.0, abs=0.25)

    # Load verbatim from head.pt alone (no sample file needed)
    loaded = load_label_head(tmp_path / "head_out" / "head.pt", device="cpu")
    assert torch.allclose(loaded.h_ctr, head.h_ctr)


def test_train_head_scope_all_uses_every_antenna_and_holds_out_antennas(
    tmp_path: Path,
) -> None:
    """head_scope='all' trains on every labelled nonzero sample pixel, validates on
    whole held-out antennas (never the ref antenna), keeps h_ctr from the ref antenna."""
    sample, clusterer = _make_synthetic_sample(coherent=True, n_ants=8, seed=3)
    n_nz = int((sample["x"][:, 0] > 0).sum())

    _, s_ref, reg = train_perfield_1ant_head(
        sample, clusterer, tmp_path / "ref", config=FlaggerConfig(hidden_dim=16),
        epochs=5, batch_size=256, device="cpu",
    )
    head, s_all, _ = train_perfield_1ant_head(
        sample, clusterer, tmp_path / "all",
        config=FlaggerConfig(hidden_dim=16, head_scope="all"),
        epochs=5, batch_size=256, device="cpu",
    )
    assert s_ref["head_scope"] == "ref_ant" and s_ref["val_antennas"] == []
    assert s_all["head_scope"] == "all" and s_all["val_scheme"] == "held_out_antennas"
    assert s_all["n_train"] + s_all["n_val"] == n_nz
    assert s_all["n_train"] > s_ref["n_train"]
    assert reg.ref_ant not in s_all["val_antennas"] and len(s_all["val_antennas"]) >= 1
    assert s_all["train_seconds"] > 0.0
    assert float(head.h_ctr.mean()) == pytest.approx(1.0, abs=0.25)


def test_flagger_config_rejects_unknown_head_scope() -> None:
    with pytest.raises(ValueError, match="head_scope"):
        FlaggerConfig(head_scope="half")


def test_write_head_masks_live_pixel_ext75_and_bad_ant_postcheck(tmp_path: Path) -> None:
    """Verify:
    1. chan_extend_frac bounds validation
    2. bad_ant_pols post-check flags dead antenna rows
    3. live-pixel chan_extend_frac excludes exact-zero & dead-antenna rows
    4. batched B > 1 write_head_masks runs cleanly and returns MaskSet
    """
    rng = np.random.default_rng(9)
    nd = tmp_path / "native"
    nd.mkdir()

    # 3 antennas (0, 1, 2), 3 baselines: (0,1), (0,2), (1,2), 10 times -> 30 rows, 2 pols, 16 chans
    pairs = [(0, 1), (0, 2), (1, 2)]
    n_times, nchan = 10, 16
    nrow = n_times * len(pairs)
    a1 = np.tile([p[0] for p in pairs], n_times).astype(np.int64)
    a2 = np.tile([p[1] for p in pairs], n_times).astype(np.int64)
    times = np.repeat(np.arange(n_times, dtype=np.float64) * 2.0 + 1000.0, len(pairs))
    t_scan = (times - times[0]).astype(np.float32)

    V = np.ones((nrow, 2, nchan), dtype=np.complex64)
    # Make baseline (0, 2) and (1, 2) exact zero on pol 1 (20 out of 30 rows = 66.7% zeros!)
    zero_rows = (a1 == 2) | (a2 == 2)
    V[zero_rows, 1, :] = 0.0 + 0.0j
    np.save(nd / "spw0_vis.npy", V)
    np.savez(
        nd / "spw0_meta.npz",
        chan_freq=np.linspace(1.0e9, 1.1e9, nchan),
        ant1=a1,
        ant2=a2,
        scan=np.ones(nrow, dtype=np.int64),
        time=times,
        t_scan=t_scan,
        el=np.full((nrow, 2), 0.8, dtype=np.float32),
        uvw=rng.uniform(50.0, 200.0, size=(nrow, 3)),
        bbc=np.int64(0),
    )

    mcfg = V2ModelConfig(
        d_model=16,
        n_layers=1,
        n_heads=2,
        ffn_dim=32,
        enc_dim=8,
        dec_dim=8,
        latent_dim=8,
        chunk_size=16,
        grad_ckpt=False,
    )
    model = V2PixelTransformer(mcfg).eval()

    # Construct a deterministic linear head that always predicts class 0 (good)
    hcfg = V2HeadConfig(in_dim=10, h_dim=8, hidden_dim=0, use_x=False, use_phase=True, n_classes=2, center_good=True)
    head = V2LabelHead(hcfg).eval()
    with torch.no_grad():
        head.net.weight.zero_()
        head.net.bias.copy_(torch.tensor([10.0, -10.0]))
    # Register antenna 2, pol 0 as a bad antenna via per-antenna fault post-check
    head.bad_ant_pols = [(2, 0)]

    with pytest.raises(ValueError, match="chan_extend_frac"):
        write_head_masks(model, head, nd, tmp_path / "bad", chunk_size=16, chan_extend_frac=0.0)
    with pytest.raises(ValueError, match="chan_extend_frac"):
        write_head_masks(model, head, nd, tmp_path / "bad", chunk_size=16, chan_extend_frac=1.5)

    # With 20/30 rows dead on pol 0 (bad_ant_pols) and 20/30 rows exact-zero on pol 1,
    # total flagged fraction is 66.7% per channel, while LIVE flagged fraction is 0.0%!
    # So chan_extend_frac=0.60 must NOT extend any channel to 100%!
    mset = write_head_masks(
        model,
        head,
        nd,
        tmp_path / "masks",
        chunk_size=16,
        time_window=5,
        chan_extend_frac=0.60,
        mask_label="vistok",
        max_batch_groups=4,
    )
    assert mset.label == "vistok"
    mask = np.load(mset.spw_files[0])
    assert mask.shape == (nrow, 2, nchan)
    # Bad antenna 2 pol 0 is 100% flagged
    assert mask[zero_rows, 0, :].all()
    # Exact-zero pol 1 rows are 100% flagged
    assert mask[zero_rows, 1, :].all()
    # Healthy baseline (0, 1) is 0% flagged because live-pixel flag fraction was 0% < 60%!
    assert not mask[~zero_rows, :, :].any()
    assert mset.accounting is not None
    assert mset.accounting.live_pct == pytest.approx(0.0, abs=1e-6)


def test_select_sample_groups_one_window_per_scan_chunk_and_reweights():
    from types import SimpleNamespace

    from visibility_tokenizer.flagger.cluster import _select_sample_groups

    keys = []
    for scan, n_win in ((1, 10), (2, 4)):
        for tw in range(n_win):
            for rank in (0, 1):
                keys.append((0, scan, tw, rank))
    ds = SimpleNamespace(group_keys=np.array(keys, dtype=np.int64), n_groups=len(keys))
    rng = np.random.default_rng(0)

    assert _select_sample_groups(ds, None, 0.01, rng) == (None, None)

    gids, p_g = _select_sample_groups(ds, 1, 0.01, rng)
    picked = ds.group_keys[gids]
    assert len(gids) == 4
    assert sorted({(int(k[1]), int(k[3])) for k in picked}) == [(1, 0), (1, 1), (2, 0), (2, 1)]
    for g in gids:
        n_win = 10 if ds.group_keys[g, 1] == 1 else 4
        assert p_g[g] == pytest.approx(0.01 * n_win)
