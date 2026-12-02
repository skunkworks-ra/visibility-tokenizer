"""Tests for CLI defaults, argument validation, _work/ stage fingerprinting, and viz/."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from visibility_tokenizer.cli import (
    build_parser,
    flagger_config_from_args,
    parse_chan_extend_frac,
)
from visibility_tokenizer.contracts import (
    FieldData,
    FlagAccounting,
    FlaggerConfig,
    ImageStats,
    RegimeDecision,
    RescuedReport,
)
from visibility_tokenizer.workflows import (
    ALL_STAGES,
    FieldStageDirs,
    build_provenance,
    is_stage_done,
    mark_stage_done,
    read_stage_done,
    stage_fingerprint,
)


# ---------------------------------------------------------------------------
# CLI defaults vs FlaggerConfig()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subcmd_argv",
    [
        ["flag", "dummy.ms", "--model", "bundle", "--out", "out"],
        ["benchmark", "dummy.ms", "--out", "out"],
        ["rescue-image", "dummy.ms", "--out", "out"],
    ],
)
def test_cli_defaults_match_flagger_config_exact(subcmd_argv: list[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(subcmd_argv)
    expected = FlaggerConfig()
    actual = flagger_config_from_args(args)
    assert actual == expected
    for f in dataclasses.fields(FlaggerConfig):
        assert getattr(args, f.name) == getattr(expected, f.name), (
            f"CLI default drift on field {f.name!r}: "
            f"{getattr(args, f.name)!r} != {getattr(expected, f.name)!r}"
        )


def test_cli_chan_extend_frac_none_and_valid() -> None:
    parser = build_parser()
    args_none = parser.parse_args(
        [
            "flag",
            "dummy.ms",
            "--model",
            "bundle",
            "--out",
            "out",
            "--chan-extend-frac",
            "none",
            "--seed",
            "42",
        ]
    )
    cfg = flagger_config_from_args(args_none)
    assert cfg.chan_extend_frac is None
    assert cfg.seed == 42

    args_one = parser.parse_args(
        [
            "flag",
            "dummy.ms",
            "--model",
            "bundle",
            "--out",
            "out",
            "--chan-extend-frac",
            "1.0",
        ]
    )
    assert flagger_config_from_args(args_one).chan_extend_frac == 1.0


@pytest.mark.parametrize("bad_val", ["0", "0.0", "-0.25", "1.01", "2.5", "abc"])
def test_cli_chan_extend_frac_invalid_bounds(bad_val: str) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "flag",
                "dummy.ms",
                "--model",
                "bundle",
                "--out",
                "out",
                "--chan-extend-frac",
                bad_val,
            ]
        )


def test_parse_chan_extend_frac_direct() -> None:
    assert parse_chan_extend_frac("NONE") is None
    assert parse_chan_extend_frac(None) is None
    assert parse_chan_extend_frac("0.75") == pytest.approx(0.75)


def test_cli_clean_work_default_is_false() -> None:
    parser = build_parser()
    args = parser.parse_args(["flag", "dummy.ms", "--model", "b", "--out", "o"])
    assert args.clean_work is False
    args_clean = parser.parse_args(
        ["flag", "dummy.ms", "--model", "b", "--out", "o", "--clean-work"]
    )
    assert args_clean.clean_work is True


# ---------------------------------------------------------------------------
# _work/ stage layout & atomic .done fingerprinting
# ---------------------------------------------------------------------------


def test_work_stage_dirs_layout(tmp_path: Path) -> None:
    dirs = FieldStageDirs.for_field(tmp_path, 0, "3C 138/cal")
    assert dirs.root == tmp_path / "_work" / "field0_3C_138_cal"
    assert [
        dirs.extract.name,
        dirs.cluster.name,
        dirs.head.name,
        dirs.masks.name,
        dirs.benchmark.name,
        dirs.rescue.name,
    ] == list(ALL_STAGES)


def test_stage_fingerprinting_atomic_done(tmp_path: Path) -> None:
    stage_dir = tmp_path / "_work" / "field0_test" / "01_extract"
    stage_dir.mkdir(parents=True)
    art = stage_dir / "spw0_vis.npy"
    np.save(art, np.zeros((2, 2, 4), dtype=np.complex64))

    fp1 = stage_fingerprint({"ms": "/a/b.ms", "field": 0, "cfg": FlaggerConfig()})
    fp2 = stage_fingerprint({"cfg": FlaggerConfig(), "field": 0, "ms": "/a/b.ms"})
    fp_diff = stage_fingerprint(
        {"ms": "/a/b.ms", "field": 0, "cfg": FlaggerConfig(seed=1)}
    )
    assert fp1 == fp2
    assert fp1 != fp_diff

    assert not is_stage_done(stage_dir, fp1)

    done_path = mark_stage_done(
        stage_dir,
        fp1,
        stage="01_extract",
        artifacts=["spw0_vis.npy"],
        metadata={"nrow": 2},
    )
    assert done_path.is_file()
    rec = read_stage_done(stage_dir)
    assert rec is not None
    assert rec["fingerprint"] == fp1
    assert rec["stage"] == "01_extract"

    # Matches fingerprint and existing artifact
    assert is_stage_done(stage_dir, fp1)
    # Different fingerprint invalidates stage
    assert not is_stage_done(stage_dir, fp_diff)
    # Deleting artifact invalidates stage even with matching fingerprint
    art.unlink()
    assert not is_stage_done(stage_dir, fp1)


def test_build_provenance_has_required_fields(tmp_path: Path) -> None:
    cfg = FlaggerConfig(resolution=4.0, chan_extend_frac=0.75, seed=7)
    fd = FieldData(
        field_id=0,
        field_name="3C138",
        native_dir=str(tmp_path),
        dd_ids=(0, 1),
        dd_to_spw={0: 0, 1: 1},
        nchan_per_dd={0: 128, 1: 64},
        nrows_per_dd={0: 100, 1: 100},
        npol=2,
        corr_names=("RR", "LL"),
        ant_names=("ea01", "ea02"),
    )
    regime = RegimeDecision(
        coherent_sky=True,
        sky_resultant=0.999,
        sky_med_cos=0.999,
        ref_ant=0,
        ref_ant_name="ea01",
    )
    acc = FlagAccounting(
        label="vistok",
        parallel_hand_flagged=30,
        parallel_hand_total=100,
        parallel_hand_pct=30.0,
    )
    prov = build_provenance(
        bundle=tmp_path / "bundle",
        config=cfg,
        field_data=fd,
        regime=regime,
        accounting=acc,
    )
    for key in (
        "git_commit",
        "git_dirty",
        "bundle",
        "flagger_config",
        "chan_extend_frac",
        "seed",
        "spw_nchan",
        "regime",
        "flag_accounting",
    ):
        assert key in prov
    assert prov["chan_extend_frac"] == 0.75
    assert prov["spw_nchan"] == {"0": 128, "1": 64}
    assert prov["regime"]["coherent_sky"] is True


# ---------------------------------------------------------------------------
# viz/ purity (no casatools) & smoke rendering
# ---------------------------------------------------------------------------


def test_viz_does_not_import_casatools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "casatools", None)
    monkeypatch.setitem(sys.modules, "casatasks", None)
    monkeypatch.setitem(sys.modules, "aoflagger", None)
    import importlib

    import visibility_tokenizer.viz as viz_mod

    importlib.reload(viz_mod)
    assert hasattr(viz_mod, "plot_baseline_mask_comparison")
    assert hasattr(viz_mod, "plot_calibrated_spectrum")
    assert hasattr(viz_mod, "plot_continuum_comparison")
    assert hasattr(viz_mod, "plot_rescued_band_comparison")


def test_viz_waterfall_unequal_spw_times(tmp_path: Path) -> None:
    from visibility_tokenizer.viz.waterfall import plot_baseline_mask_comparison

    native = tmp_path / "native"
    masks = tmp_path / "masks"
    native.mkdir()
    masks.mkdir()

    rng = np.random.default_rng(0)
    # SPW 0 has 4 integrations, SPW 1 has 6 integrations (unequal integration counts!)
    for spw, n_t, f0 in ((0, 4, 1.0e9), (1, 6, 1.2e9)):
        vis = (rng.normal(1.0, 0.1, (n_t, 2, 16)) + 1j * rng.normal(0.0, 0.1, (n_t, 2, 16))).astype(
            np.complex64
        )
        np.save(native / f"spw{spw}_vis.npy", vis)
        np.savez(
            native / f"spw{spw}_meta.npz",
            ant1=np.zeros(n_t, dtype=np.int16),
            ant2=np.ones(n_t, dtype=np.int16),
            time=np.arange(n_t, dtype=np.float64) * 10.0,
            chan_freq=np.linspace(f0, f0 + 1e8, 16),
            ant_names=np.array(["ea01", "ea02"]),
        )
        m = np.zeros((n_t, 2, 16), dtype=bool)
        m[:, :, 4:6] = True
        np.save(masks / f"spw{spw}_vistok.npy", m)

    out_png, totals = plot_baseline_mask_comparison(
        native,
        [("none", None, None), ("vistok", masks, "vistok")],
        ant1=0,
        ant2=1,
        out_path=tmp_path / "wf.png",
        chan_block=8,
    )
    assert out_png.is_file()
    assert totals["none"][0] == 0
    assert totals["vistok"][0] > 0


def test_viz_spectra_and_images_smoke(tmp_path: Path) -> None:
    from visibility_tokenizer.viz.images import (
        plot_continuum_comparison,
        plot_rescued_band_comparison,
    )
    from visibility_tokenizer.viz.spectra import (
        compute_spw_edge_mask,
        plot_calibrated_spectrum,
        plot_per_antenna_spectra,
    )

    freq = np.linspace(1.0, 2.0, 64)
    model = np.full(64, 5.0)
    vistok = np.full(64, 5.01)
    vistok[20:25] = np.nan  # 100%-flagged region -> shaded
    rflag = np.full(64, 5.02)
    edge = compute_spw_edge_mask([32, 32], trim_edge=2)
    assert edge.sum() == 8

    p1 = plot_calibrated_spectrum(
        tmp_path / "spec.png",
        freq,
        {"rflag": rflag, "vistok": vistok},
        {"rflag": 0.4, "vistok": 0.3},
        {"rflag": 0.41, "vistok": 0.31},
        model=model,
        edge_mask=edge,
    )
    assert p1.is_file()

    p2 = plot_per_antenna_spectra(
        tmp_path / "ant.png",
        freq,
        ["ea01", "ea02"],
        {
            "rflag": {"ea01": rflag, "ea02": rflag},
            "vistok": {"ea01": vistok, "ea02": vistok},
        },
        {"rflag": 0.4, "vistok": 0.3},
    )
    assert p2.is_file()

    img = np.zeros((32, 32), dtype=np.float32)
    img[16, 16] = 5.0
    res = np.random.default_rng(0).normal(0.0, 1e-3, (32, 32)).astype(np.float32)
    st = ImageStats(
        label="vistok",
        ok=True,
        peak_jy_beam=5.0,
        off_source_rms_jy_beam=1e-3,
        dynamic_range=5000.0,
        cell_arcsec=1.0,
        imsize=32,
        beam_major_arcsec=4.0,
        beam_minor_arcsec=3.0,
    )
    p3 = plot_continuum_comparison(
        tmp_path / "cont.png",
        {"vistok": (img, res), "rflag": None},
        {"vistok": st, "rflag": ImageStats(label="rflag", ok=False, error="all_flagged")},
    )
    assert p3.is_file()

    rep = RescuedReport(
        dataset="22A-256",
        field_name="3C138",
        comparator="rflag",
        rescued_pixel_count=100,
        total_pixel_count=1000,
        rescued_pixel_pct=10.0,
        rescued_survival_pct=99.0,
        rescued_ratio_median=1.001,
        shared_clean_image=st,
        rescued_only_image=st,
        vistok_full_image=st,
        comparator_full_image=st,
        rms_reduction_pct=-8.5,
        dr_gain_ratio=1.12,
        bp_smoothness_rescued_rms=0.002,
        bp_smoothness_shared_rms=0.0019,
    )
    p4 = plot_rescued_band_comparison(
        tmp_path / "rescue.png",
        rep,
        {
            "shared_clean": (img, res),
            "rescued_only": (img, res),
            "vistok_full": (img, res),
            "comparator_full": (img, res),
        },
    )
    assert p4.is_file()


def test_viz_cluster_diagnostics_smoke(tmp_path: Path) -> None:
    import json

    from visibility_tokenizer.viz.clusters import (
        plot_cluster_diagnostics,
        summarize_clusters,
    )

    rng = np.random.default_rng(0)
    n = 300
    # 5 synthetic clusters: 0=good, 1=RFI(amp), 2=RFI(closure), 3=incoherent, 4=zeros
    lab = np.repeat(np.arange(5, dtype=np.int16), 60)
    freq = np.linspace(1.0e9, 2.0e9, n)
    amp = np.full(n, 1.0, dtype=np.float32)
    amp[60:120] = 3.5  # RFI amp excess
    amp[120:180] = 1.1  # RFI graph closure (inside continuum envelope)
    amp[180:240] = 0.9  # incoherent
    amp[240:300] = 0.0  # zeros
    cos_p = np.ones(n, dtype=np.float32)
    sin_p = np.zeros(n, dtype=np.float32)
    angles = rng.uniform(-np.pi, np.pi, 60)
    cos_p[180:240] = np.cos(angles).astype(np.float32)
    sin_p[180:240] = np.sin(angles).astype(np.float32)
    x = np.stack([amp, cos_p, sin_p], axis=1)

    sample_path = tmp_path / "sample_latent.npz"
    np.savez(sample_path, x=x, freq=freq)

    xp = rng.normal(0.0, 1.0, (n, 4)).astype(np.float32)
    names = {0: "good", 1: "RFI", 2: "RFI", 3: "incoherent", 4: "zeros"}
    tags = {0: ["good"], 1: ["RFI"], 2: ["RFI"], 3: ["incoherent"], 4: ["zeros"]}
    clust_path = tmp_path / "clusterer.npz"
    np.savez(
        clust_path,
        Xp_sample=xp,
        lab_sample=lab,
        cluster_ids=np.arange(5, dtype=np.int16),
        explained_variance_ratio=np.array([0.5, 0.25, 0.15, 0.1], dtype=np.float32),
        names=np.array(json.dumps(names)),
        tags=np.array(json.dumps(tags)),
        modularity=np.array(0.85),
        resolution=np.array(4.0),
        continuum_slope=np.array(-0.3),
        continuum_intercept=np.array(1.1),
        continuum_lo=np.array(-0.4),
        continuum_hi=np.array(0.4),
    )

    info = summarize_clusters(sample_path, clust_path)
    assert info["n_clusters"] == 5
    assert info["category_cluster_counts"] == {
        "good": 1,
        "RFI (amplitude excess)": 1,
        "RFI (graph closure)": 1,
        "incoherent": 1,
        "antenna / zeros / faint": 1,
    }

    out_png, _ = plot_cluster_diagnostics(
        sample_path, clust_path, tmp_path / "cluster_diag.png"
    )
    assert out_png.is_file()



def test_flag_requires_role_and_one_field(tmp_path: Path) -> None:
    from visibility_tokenizer.cli import main

    base = ["flag", str(tmp_path / "x.ms"), "--model", "m", "--out", str(tmp_path)]
    for extra in ([], ["--field", "0"], ["--role", "target"], ["--role", "target", "--field", "0", "1"]):
        with pytest.raises(SystemExit):
            main(base + extra)
