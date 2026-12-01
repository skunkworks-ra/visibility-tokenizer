"""Unit tests for v2 training loop, 5-style masking, validation early stopping,
safetensors bundle round-trip, and CLI wrapper."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from visibility_tokenizer.encoder.dataset import V2PixelBatch, V2VisDataset, collate_v2_pixels
from visibility_tokenizer.encoder.model import (
    CONFIG_FILENAME,
    WEIGHTS_FILENAME,
    V2ModelConfig,
    V2PixelTransformer,
    load_v2_bundle,
    pick_device,
    save_v2_bundle,
)
from visibility_tokenizer.encoder.train import (
    V2_STYLES,
    V2TrainConfig,
    evaluate_v2,
    improved,
    make_v2_pixel_mask,
    train_v2,
    v2_pixel_styles,
    v2_recon_loss,
)


def _write_fake_native_dir(
    path: Path,
    *,
    n_ant: int = 4,
    spw_ids: tuple[int, ...] = (0, 1),
    npol: int = 2,
    nchan: int = 8,
    n_times: int = 4,
    seed: int = 0,
    amp: float = 2.0,
) -> Path:
    rng = np.random.default_rng(seed)
    a1, a2 = np.triu_indices(n_ant, k=1)
    nbl = len(a1)
    n = nbl * n_times
    path.mkdir(parents=True, exist_ok=True)
    times = np.repeat(np.arange(n_times, dtype=np.float64) * 5.0, nbl)
    t_scan = np.repeat(np.arange(n_times, dtype=np.float32) * 5.0, nbl)
    uvw = rng.normal(0.0, 500.0, size=(n, 3)).astype(np.float32)
    el = np.full((n, 2), 1.0, dtype=np.float32)
    for s in spw_ids:
        phase = np.exp(1j * np.linspace(0.0, 1.5, nchan, dtype=np.float32))
        noise = 0.05 * (
            rng.normal(size=(n, npol, nchan)) + 1j * rng.normal(size=(n, npol, nchan))
        )
        V = (amp * phase[None, None, :] + noise).astype(np.complex64)
        np.save(path / f"spw{s}_vis.npy", V)
        f0 = 1.4e9 + s * 64e6
        np.savez_compressed(
            path / f"spw{s}_meta.npz",
            time=times,
            t_scan=t_scan,
            ant1=np.tile(a1, n_times).astype(np.int16),
            ant2=np.tile(a2, n_times).astype(np.int16),
            scan=np.zeros(n, dtype=np.int32),
            field=np.zeros(n, dtype=np.int16),
            uvw=uvw,
            el=el,
            chan_freq=f0 + np.arange(nchan, dtype=np.float64) * 1e6,
            keep_corr=np.arange(npol, dtype=np.int64),
            bbc=np.int16(0),
        )
    return path


def _tiny_model_cfg(**overrides) -> V2ModelConfig:
    defaults = dict(
        d_model=16,
        n_layers=1,
        n_heads=2,
        ffn_dim=32,
        enc_dim=8,
        dec_dim=8,
        latent_dim=4,
        grad_ckpt=False,
        time_axis=True,
        meta_rel=True,
        dec_meta=True,
        spw_context=True,
        min_chan_period=8,
        chunk_size=128,
        amp_mode="continuum_ratio",
    )
    defaults.update(overrides)
    return V2ModelConfig(**defaults)


def _load_train_encoder_script():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_encoder.py"
    spec = importlib.util.spec_from_file_location("train_encoder_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_batch(
    B: int = 2, T: int = 3, S: int = 2, NB: int = 5, P: int = 2, C: int = 8
) -> V2PixelBatch:
    ok = torch.ones((B, T, S, NB, P, C), dtype=torch.bool)
    # Introduce padding along T, NB, and C on batch item 1
    ok[1, -1, :, :, :, :] = False
    ok[1, :, :, -1, :, :] = False
    ok[1, :, -1, :, :, -2:] = False
    bl_ok = torch.ones((B, NB), dtype=torch.bool)
    bl_ok[1, -1] = False
    x = torch.randn((B, T, S, NB, P, C, 3), dtype=torch.float32) * ok.unsqueeze(-1)
    ant_slot = torch.zeros((B, NB, 2), dtype=torch.int64)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
    for nb, (a, b) in enumerate(pairs[:NB]):
        ant_slot[:, nb, 0] = a
        ant_slot[:, nb, 1] = b
    rank = torch.arange(S, dtype=torch.int64)[None, :].expand(B, S).clone()
    t_scan = torch.arange(T, dtype=torch.float32)[None, :].expand(B, T).clone() * 5.0
    bl_len = torch.full((B, T, NB), 100.0, dtype=torch.float32)
    el = torch.full((B, T, NB, 2), 1.0, dtype=torch.float32)
    nchan = torch.full((B, S), C, dtype=torch.int64)
    nchan[1, -1] = C - 2
    bb_frac = torch.linspace(0.0, 1.0, C, dtype=torch.float32)[None, None, :].expand(
        B, S, C
    ).clone()
    return V2PixelBatch(
        x=x,
        ok=ok,
        ant_slot=ant_slot,
        bl_ok=bl_ok,
        rank=rank,
        t_scan=t_scan,
        bl_len=bl_len,
        el=el,
        nchan=nchan,
        bb_frac=bb_frac,
        spw_ctx=None,
        spw_ctx_ok=None,
        spw_ctx_rank=None,
        row=np.zeros((B, T, S, NB), dtype=np.int64),
        chunk_meta=[[(s, 0, C) for s in range(S)] for _ in range(B)],
        group_ids=list(range(B)),
    )


@pytest.mark.parametrize("style", V2_STYLES)
def test_make_v2_pixel_mask_all_five_styles(style: str):
    batch = _make_synthetic_batch()
    gen = torch.Generator(device="cpu").manual_seed(42)
    mask = make_v2_pixel_mask(batch, style, frac=0.4, gen=gen)

    assert mask.shape == batch.ok.shape
    assert mask.dtype == torch.bool
    # Never masks padded pixels
    assert not (mask & ~batch.ok).any()
    # At least one pixel masked per batch element
    for b in range(batch.ok.shape[0]):
        assert mask[b].any()

    # Check whole-unit consistency on valid pixels for each style
    B, T, S, NB, P, C = batch.ok.shape
    if style == "channel":
        for b in range(B):
            for s in range(S):
                for c in range(C):
                    sel_ok = batch.ok[b, :, s, :, :, c]
                    if sel_ok.any():
                        vals = mask[b, :, s, :, :, c][sel_ok]
                        assert vals.all() or (~vals).all()
    elif style == "baseline":
        for b in range(B):
            for nb in range(NB):
                sel_ok = batch.ok[b, :, :, nb, :, :]
                if sel_ok.any():
                    vals = mask[b, :, :, nb, :, :][sel_ok]
                    assert vals.all() or (~vals).all()
    elif style == "spw":
        for b in range(B):
            for s in range(S):
                sel_ok = batch.ok[b, :, s, :, :, :]
                if sel_ok.any():
                    vals = mask[b, :, s, :, :, :][sel_ok]
                    assert vals.all() or (~vals).all()
    elif style == "pol":
        for b in range(B):
            for p in range(P):
                sel_ok = batch.ok[b, :, :, :, p, :]
                if sel_ok.any():
                    vals = mask[b, :, :, :, p, :][sel_ok]
                    assert vals.all() or (~vals).all()
    elif style == "time":
        for b in range(B):
            for t in range(T):
                sel_ok = batch.ok[b, t, :, :, :, :]
                if sel_ok.any():
                    vals = mask[b, t, :, :, :, :][sel_ok]
                    assert vals.all() or (~vals).all()


def test_make_v2_pixel_mask_validation_and_single_spw():
    batch = _make_synthetic_batch(S=1)
    gen = torch.Generator(device="cpu").manual_seed(0)
    # S=1 with spw style must mask the single chunk completely on valid pixels
    mask = make_v2_pixel_mask(batch, "spw", frac=0.3, gen=gen)
    assert torch.equal(mask, batch.ok)

    with pytest.raises(ValueError, match="unknown v2 pixel mask style"):
        make_v2_pixel_mask(batch, "invalid", frac=0.3, gen=gen)
    with pytest.raises(ValueError, match="mask frac"):
        make_v2_pixel_mask(batch, "channel", frac=0.0, gen=gen)
    with pytest.raises(ValueError, match="mask frac"):
        make_v2_pixel_mask(batch, "channel", frac=1.5, gen=gen)


def test_improved_and_pick_device_cpu():
    assert improved(1.0, float("inf"), 0.01)
    assert not improved(float("nan"), 1.0, 0.01)
    assert not improved(-0.60, -0.62, 0.01)
    assert improved(-0.70, -0.62, 0.01)
    assert pick_device("cpu") == "cpu"


def test_v2_recon_loss_nll_and_mse(tmp_path: Path):
    fdir = _write_fake_native_dir(tmp_path / "f0", seed=1)
    ds = V2VisDataset([fdir], chunk_size=128, time_window=2, spw_context=True)
    batch = collate_v2_pixels(ds, [0], device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(7)
    mask = make_v2_pixel_mask(batch, "channel", 0.3, gen)

    cfg_nll = _tiny_model_cfg(nll=True)
    model_nll = V2PixelTransformer(cfg_nll)
    mse, loss = v2_recon_loss(model_nll, batch, mask, cfg_nll, style="channel")
    assert torch.isfinite(mse) and mse.item() >= 0.0
    assert torch.isfinite(loss)
    loss.backward()

    cfg_mse = _tiny_model_cfg(nll=False)
    model_mse = V2PixelTransformer(cfg_mse)
    mse2, loss2 = v2_recon_loss(model_mse, batch, mask, cfg_mse, style="channel")
    assert torch.equal(mse2, loss2)


def test_evaluate_v2_returns_all_five_styles_deterministically(tmp_path: Path):
    fdir = _write_fake_native_dir(tmp_path / "f0", seed=2)
    ds = V2VisDataset([fdir], chunk_size=128, time_window=2, spw_context=True)
    cfg = _tiny_model_cfg()
    model = V2PixelTransformer(cfg)
    model.train()

    styles = v2_pixel_styles(ds, cfg)
    assert styles == V2_STYLES

    mse1, loss1 = evaluate_v2(ds, model, cfg, groups_per_batch=1, device="cpu")
    mse2, loss2 = evaluate_v2(ds, model, cfg, groups_per_batch=1, device="cpu")
    assert model.training is True
    assert set(mse1.keys()) == set(V2_STYLES)
    assert set(loss1.keys()) == set(V2_STYLES)
    for s in V2_STYLES:
        assert np.isfinite(mse1[s]) and mse1[s] >= 0.0
        assert np.isfinite(loss1[s])
        assert mse1[s] == pytest.approx(mse2[s], abs=0.0)
        assert loss1[s] == pytest.approx(loss2[s], abs=0.0)


def test_train_v2_with_val_ds_saves_best_pt_and_early_stops_on_val_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    train_dir = _write_fake_native_dir(tmp_path / "train_f", seed=10)
    val_dir = _write_fake_native_dir(tmp_path / "val_f", seed=11)
    train_ds = V2VisDataset([train_dir], chunk_size=128, time_window=2, spw_context=True)
    val_ds = V2VisDataset([val_dir], chunk_size=128, time_window=2, spw_context=True)

    cfg = _tiny_model_cfg()
    tcfg = V2TrainConfig(
        epochs=10,
        groups_per_batch=1,
        lr=3e-4,
        seed=0,
        device="cpu",
        patience=2,
        min_improve=0.01,
        early_stop_metric="val_loss",
    )

    # Scripted validation trajectory:
    # ep0: val_mse=1.0, val_loss=2.0 -> best.pt saved (ep0), stale=0
    # ep1: val_mse=0.5, val_loss=2.0 -> best.pt overwritten (ep1!), val_loss flat -> stale=1
    # ep2: val_mse=0.8, val_loss=2.0 -> best.pt NOT overwritten (stays ep1), val_loss flat -> stale=2 -> STOP!
    # Even if train loss improves every epoch, early stopping must trigger on val_loss at ep2.
    scripted = [
        ({s: 1.0 for s in V2_STYLES}, {s: 2.0 for s in V2_STYLES}),
        ({s: 0.5 for s in V2_STYLES}, {s: 2.0 for s in V2_STYLES}),
        ({s: 0.8 for s in V2_STYLES}, {s: 2.0 for s in V2_STYLES}),
        ({s: 0.1 for s in V2_STYLES}, {s: 0.1 for s in V2_STYLES}),
    ]
    call_idx = {"i": 0}

    def fake_eval(*args, **kwargs):
        i = call_idx["i"]
        call_idx["i"] += 1
        return scripted[i]

    monkeypatch.setattr("visibility_tokenizer.encoder.train.evaluate_v2", fake_eval)

    logged_lines: list[str] = []
    out_dir = tmp_path / "run_out"
    model = train_v2(
        train_ds,
        cfg,
        tcfg,
        out_dir=out_dir,
        val_ds=val_ds,
        epoch_end=lambda ep, m, line: logged_lines.append(line),
    )

    # Stopped right after ep2 (3 epochs total: 0, 1, 2) because val_loss was stale for patience=2
    assert len(logged_lines) == 3
    assert len(model._history) == 3
    for line in logged_lines:
        assert "val_mse" in line
        for s in V2_STYLES:
            assert s in line

    best_pt = out_dir / "best.pt"
    assert best_pt.exists()
    ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    assert ck["best_epoch"] == 1
    assert ck["best_val_mse"] == pytest.approx(0.5)
    assert model._best_epoch == 1


def test_train_v2_without_val_ds_saves_best_pt(tmp_path: Path):
    train_dir = _write_fake_native_dir(tmp_path / "train_only", seed=12)
    train_ds = V2VisDataset([train_dir], chunk_size=128, time_window=2, spw_context=True)
    cfg = _tiny_model_cfg()
    tcfg = V2TrainConfig(
        epochs=2,
        groups_per_batch=1,
        lr=1e-3,
        seed=0,
        device="cpu",
        patience=5,
    )
    out_dir = tmp_path / "run_noval"
    model = train_v2(train_ds, cfg, tcfg, out_dir=out_dir)
    assert (out_dir / "best.pt").exists()
    assert len(model._history) == 2
    assert model._last_val_mse is None


def test_save_and_load_v2_bundle_bit_identical(tmp_path: Path):
    fdir = _write_fake_native_dir(tmp_path / "bundle_f", seed=20)
    ds = V2VisDataset([fdir], chunk_size=128, time_window=2, spw_context=True)
    batch = collate_v2_pixels(ds, [0], device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(99)
    mask = make_v2_pixel_mask(batch, "channel", 0.3, gen)

    cfg = _tiny_model_cfg()
    torch.manual_seed(123)
    model = V2PixelTransformer(cfg).eval()

    with torch.no_grad():
        mu_orig, logv_orig, h_orig = model.forward_batch(batch, mask, mask_style="channel")

    bundle_dir = tmp_path / "v2_bundle"
    save_v2_bundle(model, cfg, bundle_dir, meta={"epoch": 7, "best_val_mse": 0.123})

    assert (bundle_dir / CONFIG_FILENAME).exists()
    assert (bundle_dir / WEIGHTS_FILENAME).exists()
    raw_cfg = json.loads((bundle_dir / CONFIG_FILENAME).read_text())
    assert raw_cfg["format"] == "visibility-tokenizer-v2"

    loaded_model, loaded_cfg, meta = load_v2_bundle(bundle_dir, device="cpu")
    assert loaded_cfg == cfg
    assert isinstance(loaded_cfg.chan_periods, tuple)
    assert isinstance(loaded_cfg.time_periods, tuple)
    assert isinstance(loaded_cfg.bl_periods, tuple)
    assert isinstance(loaded_cfg.el_periods, tuple)
    assert meta["epoch"] == 7
    assert meta["best_val_mse"] == pytest.approx(0.123)
    assert loaded_model.training is False

    with torch.no_grad():
        mu_load, logv_load, h_load = loaded_model.forward_batch(
            batch, mask, mask_style="channel"
        )

    assert torch.equal(mu_orig, mu_load)
    assert logv_orig is not None and logv_load is not None
    assert torch.equal(logv_orig, logv_load)
    assert torch.equal(h_orig, h_load)

    with pytest.raises(FileNotFoundError):
        load_v2_bundle(tmp_path / "missing_bundle")

    # Missing format key must raise ValueError (not KeyError)
    bad_dir = tmp_path / "bad_bundle"
    bad_dir.mkdir()
    (bad_dir / CONFIG_FILENAME).write_text(json.dumps({"model_cfg": {}}))
    (bad_dir / WEIGHTS_FILENAME).write_bytes(b"")
    with pytest.raises(ValueError, match="unsupported or incomplete bundle config"):
        load_v2_bundle(bad_dir)

    # Wrong format or missing model_cfg must also raise ValueError
    (bad_dir / CONFIG_FILENAME).write_text(json.dumps({"format": "visibility-tokenizer-v2"}))
    with pytest.raises(ValueError, match="unsupported or incomplete bundle config"):
        load_v2_bundle(bad_dir)


def test_v2_pixel_styles_respects_time_axis_and_empty_group_guards(tmp_path: Path):
    fdir = _write_fake_native_dir(tmp_path / "guard_f", seed=25)
    ds = V2VisDataset([fdir], chunk_size=128, time_window=2, spw_context=True)

    cfg_notime = _tiny_model_cfg(time_axis=False)
    assert "time" not in v2_pixel_styles(ds, cfg_notime)
    assert "time" in v2_pixel_styles(ds, _tiny_model_cfg(time_axis=True))

    model = V2PixelTransformer(cfg_notime)
    model.train()
    with pytest.raises(ValueError, match="group_ids must be non-empty"):
        evaluate_v2(ds, model, cfg_notime, group_ids=[], device="cpu")
    assert model.training is True

    class _EmptyDS:
        n_groups = 0

    with pytest.raises(ValueError, match="at least 1 group"):
        train_v2(_EmptyDS(), cfg_notime, V2TrainConfig(epochs=1, device="cpu"))


def test_cli_check_one_group_cpu(tmp_path: Path):
    fdir = _write_fake_native_dir(tmp_path / "cli_f", seed=30)
    out_dir = tmp_path / "cli_check"
    mod = _load_train_encoder_script()

    mod.main(
        [
            str(fdir),
            "--amp-mode",
            "continuum_ratio",
            "--chunk-size",
            "128",
            "--time-window",
            "2",
            "--check-one-group",
            "--groups-per-batch",
            "1",
            "--device",
            "cpu",
            "--d-model",
            "16",
            "--n-layers",
            "1",
            "--n-heads",
            "2",
            "--latent-dim",
            "4",
            "--no-grad-ckpt",
            "--out",
            str(out_dir),
        ]
    )

    check_path = out_dir / "check.json"
    assert check_path.exists()
    data = json.loads(check_path.read_text())
    assert data["device"] == "cpu"
    assert data["n_params"] > 0
    assert data["styles"] == list(V2_STYLES)
    for s in V2_STYLES:
        assert np.isfinite(data[f"{s}_fwd_bwd_s"])
        assert np.isfinite(data[f"{s}_mse"])
        assert np.isfinite(data[f"{s}_loss"])


def test_train_v2_early_stops_on_val_mse_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    train_dir = _write_fake_native_dir(tmp_path / "train_mse", seed=40)
    val_dir = _write_fake_native_dir(tmp_path / "val_mse", seed=41)
    train_ds = V2VisDataset([train_dir], chunk_size=128, time_window=2, spw_context=True)
    val_ds = V2VisDataset([val_dir], chunk_size=128, time_window=2, spw_context=True)

    cfg = _tiny_model_cfg()
    tcfg = V2TrainConfig(
        epochs=10,
        groups_per_batch=1,
        lr=3e-4,
        seed=0,
        device="cpu",
        patience=2,
        min_improve=0.01,
    )
    assert tcfg.early_stop_metric == "val_mse"

    # val_loss gets WORSE every epoch, while val_mse improves on ep1 then stalls on ep2, ep3.
    # Default val_mse early stopping must NOT stop at ep2 (val_loss stale=2), and MUST stop at ep3.
    scripted = [
        ({s: 1.0 for s in V2_STYLES}, {s: 1.0 for s in V2_STYLES}),
        ({s: 0.8 for s in V2_STYLES}, {s: 2.0 for s in V2_STYLES}),
        ({s: 0.8 for s in V2_STYLES}, {s: 3.0 for s in V2_STYLES}),
        ({s: 0.8 for s in V2_STYLES}, {s: 4.0 for s in V2_STYLES}),
    ]
    call_idx = {"i": 0}

    def fake_eval(*args, **kwargs):
        i = call_idx["i"]
        call_idx["i"] += 1
        return scripted[i]

    monkeypatch.setattr("visibility_tokenizer.encoder.train.evaluate_v2", fake_eval)

    out_dir = tmp_path / "run_val_mse"
    model = train_v2(train_ds, cfg, tcfg, out_dir=out_dir, val_ds=val_ds)
    assert len(model._history) == 4
    assert model._best_epoch == 1
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "best.pt").exists()
    last_ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert last_ck["epoch"] == 3
    assert "optimizer_state_dict" in last_ck
    assert last_ck["early_stop_metric"] == "val_mse"


def test_train_v2_resume_from_last_pt_and_legacy_best_pt(tmp_path: Path):
    train_dir = _write_fake_native_dir(tmp_path / "res_train", seed=50)
    val_dir = _write_fake_native_dir(tmp_path / "res_val", seed=51)
    train_ds = V2VisDataset([train_dir], chunk_size=128, time_window=2, spw_context=True)
    val_ds = V2VisDataset([val_dir], chunk_size=128, time_window=2, spw_context=True)

    cfg = _tiny_model_cfg()
    out_dir = tmp_path / "run_resume"

    # Run epochs 0..1
    tcfg1 = V2TrainConfig(
        epochs=2, groups_per_batch=1, lr=3e-4, seed=0, device="cpu", patience=10
    )
    train_v2(train_ds, cfg, tcfg1, out_dir=out_dir, val_ds=val_ds)
    last_ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert last_ck["epoch"] == 1
    assert len(last_ck["history"]) == 2

    # Resume from run dir (auto-picks last.pt) through epoch 3
    tcfg2 = V2TrainConfig(
        epochs=4, groups_per_batch=1, lr=3e-4, seed=0, device="cpu", patience=10
    )
    model2 = train_v2(
        train_ds, cfg, tcfg2, out_dir=out_dir, val_ds=val_ds, resume=out_dir
    )
    assert [h["epoch"] for h in model2._history] == [0, 1, 2, 3]
    last_ck2 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert last_ck2["epoch"] == 3

    # Also test resuming from a legacy weights-only best.pt (no optimizer_state_dict/stale/history)
    legacy_path = tmp_path / "legacy_best.pt"
    legacy_payload = {
        "format": "visibility-tokenizer-v2",
        "state_dict": last_ck["state_dict"],
        "model_cfg": last_ck["model_cfg"],
        "epoch": 1,
        "best_epoch": 1,
        "best_metric": last_ck["best_metric"],
        "best_val_mse": last_ck["best_val_mse"],
        "val_mse_by_style": last_ck["val_mse_by_style"],
    }
    torch.save(legacy_payload, legacy_path)
    out_legacy = tmp_path / "run_from_legacy"
    tcfg3 = V2TrainConfig(
        epochs=3, groups_per_batch=1, lr=3e-4, seed=0, device="cpu", patience=10
    )
    model3 = train_v2(
        train_ds, cfg, tcfg3, out_dir=out_legacy, val_ds=val_ds, resume=legacy_path
    )
    assert [h["epoch"] for h in model3._history] == [2]
    assert (out_legacy / "last.pt").exists()


def test_cli_resume_auto_cpu(tmp_path: Path):
    train_dir = _write_fake_native_dir(tmp_path / "cli_res_tr", seed=60)
    val_dir = _write_fake_native_dir(tmp_path / "cli_res_va", seed=61)
    out_dir = tmp_path / "cli_res_out"
    mod = _load_train_encoder_script()

    common = [
        str(train_dir),
        "--val-native-dir",
        str(val_dir),
        "--amp-mode",
        "continuum_ratio",
        "--chunk-size",
        "128",
        "--time-window",
        "2",
        "--groups-per-batch",
        "1",
        "--device",
        "cpu",
        "--d-model",
        "16",
        "--n-layers",
        "1",
        "--n-heads",
        "2",
        "--latent-dim",
        "4",
        "--no-grad-ckpt",
        "--patience",
        "10",
        "--resume",
        "--out",
        str(out_dir),
    ]
    # First invocation with bare --resume on empty dir starts at epoch 0
    mod.main(common + ["--epochs", "1"])
    ck1 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ck1["epoch"] == 0
    assert (out_dir / "bundle" / CONFIG_FILENAME).exists()

    # Second invocation with bare --resume continues from epoch 1
    mod.main(common + ["--epochs", "2"])
    ck2 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ck2["epoch"] == 1
    assert [h["epoch"] for h in ck2["history"]] == [0, 1]
