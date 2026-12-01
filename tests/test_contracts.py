"""Unit tests for visibility_tokenizer.contracts."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest

from visibility_tokenizer.contracts import (
    DEFAULT_CHAN_EXTEND_FRAC,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_KNN,
    DEFAULT_PCA_DIMS,
    DEFAULT_PHASE_COS_FLOOR,
    DEFAULT_RESOLUTION,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
    CalibrationResult,
    FieldData,
    FlagAccounting,
    FlaggerConfig,
    ImageStats,
    MaskSet,
    RegimeDecision,
    RescuedReport,
)


def test_flagger_config_defaults_and_validation():
    cfg = FlaggerConfig()
    assert cfg.resolution == DEFAULT_RESOLUTION == 4.0
    assert cfg.chan_extend_frac == DEFAULT_CHAN_EXTEND_FRAC == 0.75
    assert cfg.sample_size == DEFAULT_SAMPLE_SIZE == 200_000
    assert cfg.pca_dims == DEFAULT_PCA_DIMS == 20
    assert cfg.knn == DEFAULT_KNN == 15
    assert cfg.phase_cos_floor == DEFAULT_PHASE_COS_FLOOR == 0.95
    assert cfg.hidden_dim == DEFAULT_HIDDEN_DIM == 64
    assert cfg.seed == DEFAULT_SEED == 0

    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.resolution = 2.0  # type: ignore[misc]

    assert FlaggerConfig(chan_extend_frac=None).chan_extend_frac is None
    with pytest.raises(ValueError, match="chan_extend_frac"):
        FlaggerConfig(chan_extend_frac=0.0)
    with pytest.raises(ValueError, match="chan_extend_frac"):
        FlaggerConfig(chan_extend_frac=1.1)
    with pytest.raises(ValueError, match="resolution"):
        FlaggerConfig(resolution=0.0)


def test_all_contracts_json_roundtrip(tmp_path: Path):
    cfg = FlaggerConfig(resolution=4.0, chan_extend_frac=0.75, seed=7)
    assert FlaggerConfig.from_json(cfg.to_json()) == cfg

    acc = FlagAccounting(
        label="vistok",
        parallel_hand_flagged=320,
        parallel_hand_total=1000,
        parallel_hand_pct=32.0,
        all_corr_flagged=650,
        all_corr_total=2000,
        all_corr_pct=32.5,
        live_flagged=300,
        live_total=980,
        live_pct=30.61,
        per_spw_parallel_pct={0: 25.0, 1: 39.0},
        per_spw_all_corr_pct={0: 25.5, 1: 39.5},
    )
    assert FlagAccounting.from_json(acc.to_json()) == acc

    field_data = FieldData(
        field_id=0,
        field_name="3C138",
        native_dir="/mnt/fast/work/field0",
        dd_ids=(0, 1),
        dd_to_spw={0: 0, 1: 2},
        nchan_per_dd={0: 128, 1: 128},
        nrows_per_dd={0: 1000, 1: 1000},
        npol=2,
        corr_names=("RR", "LL"),
        ant_names=("ea01", "ea02"),
        ms_path="/mnt/fast/obs.ms",
    )
    assert FieldData.from_json(field_data.to_json()) == field_data

    regime = RegimeDecision(
        coherent_sky=True,
        sky_resultant=0.998,
        sky_med_cos=0.999,
        threshold=0.95,
        effective_good_ids=(0, 2),
        incoherent_only_ids=(4,),
        ref_ant=3,
        ref_ant_name="ea04",
    )
    assert RegimeDecision.from_json(regime.to_json()) == regime

    mask_set = MaskSet(
        label="vistok",
        mask_dir="/mnt/fast/work/masks",
        spw_files={0: "/mnt/fast/work/masks/spw0_vistok.npy"},
        accounting=acc,
        provenance={"git_commit": "abc1234", "dirty": False},
    )
    assert MaskSet.from_json(mask_set.to_json()) == mask_set

    cal = CalibrationResult(
        label="vistok",
        ok=True,
        pre_cal=acc,
        post_cal=acc,
        ratio_median=1.0008,
        ratio_mad=0.004,
        ratio_p01=0.96,
        ratio_p99=1.03,
        ratio_min=0.9544,
        ratio_max=1.041,
        furthest_dev=0.9544,
        n_valid_channels=1500,
        n_total_channels=2048,
        bp_smoothness_rms=0.002,
        per_spw_metrics={0: {"ratio_median": 1.001}},
    )
    assert CalibrationResult.from_json(cal.to_json()) == cal

    img = ImageStats(
        label="vistok_full",
        ok=True,
        image_path="/mnt/fast/img/vistok.image.tt0",
        peak_jy_beam=8.42,
        off_source_rms_jy_beam=0.0012,
        dynamic_range=7016.6,
        model_flux_jy=8.45,
        flux_ratio=0.996,
        eff_freq_ghz=1.52,
        bandwidth_ghz=0.85,
        frac_bw=0.56,
        norm_thermal_rms_jy_beam=0.0011,
        deconvolver="mtmfs",
        nterms=2,
        cell_arcsec=0.5,
        imsize=512,
        beam_major_arcsec=2.1,
        beam_minor_arcsec=1.9,
    )
    assert ImageStats.from_json(img.to_json()) == img

    rescued = RescuedReport(
        dataset="22A-256",
        field_name="3C138",
        comparator="rflag",
        rescued_pixel_count=50000,
        total_pixel_count=500000,
        rescued_pixel_pct=10.0,
        rescued_survival_pct=98.5,
        rescued_ratio_median=1.002,
        rescued_ratio_mad=0.006,
        rescued_ratio_p99=1.04,
        rescued_furthest_dev=0.95,
        bp_smoothness_rescued_rms=0.003,
        bp_smoothness_shared_rms=0.002,
        rescued_windows_ghz=((1.95, 2.00),),
        rescued_spw_chans={15: (10, 11, 12)},
        shared_clean_image=img,
        rescued_only_image=img,
        vistok_full_image=img,
        comparator_full_image=img,
        rms_reduction_pct=12.4,
        dr_gain_ratio=1.14,
        cross_field_transfer_ok=True,
        provenance={"comparator": "rflag"},
    )
    out = rescued.write_json(tmp_path / "rescued.json")
    assert RescuedReport.read_json(out) == rescued


def test_contracts_stdlib_and_numpy_only():
    code = (
        "import sys, visibility_tokenizer.contracts; "
        "bad = [m for m in ('torch', 'casatools', 'casatasks', 'aoflagger', 'matplotlib') "
        "if m in sys.modules]; "
        "assert not bad, f'unexpected imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
