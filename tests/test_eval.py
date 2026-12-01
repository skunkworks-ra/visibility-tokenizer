"""Tier 2 tests for `visibility_tokenizer.eval` (spectrum, calibrate, imaging, rescued)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from visibility_tokenizer.contracts import CalibrationResult, ImageStats, RescuedReport
from visibility_tokenizer.eval import (
    C_MPS,
    RAD_TO_ARCSEC,
    bandpass_smoothness_rms,
    calibrate_masks,
    compute_ratio_metrics,
    compute_rescued_mask,
    derive_imaging_geometry,
    edge_mask,
    evaluate_rescued_band,
    evaluate_rescued_pixels,
    find_rescued_channels,
    measure_image_stats,
    round_sig,
    spectrum_metrics,
)


def _scalar_col(vtype: str) -> dict[str, Any]:
    return {
        "valueType": vtype,
        "dataManagerType": "StandardStMan",
        "dataManagerGroup": "SSM",
        "option": 0,
        "maxlen": 0,
        "comment": "",
    }


def _array_col(vtype: str, ndim: int) -> dict[str, Any]:
    d = _scalar_col(vtype)
    d["ndim"] = ndim
    return d


def _make_eval_ms(
    ms_dir: Path,
    *,
    rows: list[tuple[int, int, int, int, int, float]],
    dd_specs: list[tuple[int, int]],
    spw_freqs: list[np.ndarray],
    pol_corr_types: list[list[int]],
    max_uv_m: float = 1000.0,
    ant_names: tuple[str, ...] = ("ea01", "ea02", "ea03"),
    corr_val: float = 10.0,
    model_val: float = 10.0,
) -> Path:
    pytest.importorskip("casatools")
    from casatools import table

    ms = str(ms_dir)
    nrow = len(rows)
    desc: dict[str, Any] = {
        "DATA_DESC_ID": _scalar_col("int"),
        "FIELD_ID": _scalar_col("int"),
        "ANTENNA1": _scalar_col("int"),
        "ANTENNA2": _scalar_col("int"),
        "SCAN_NUMBER": _scalar_col("int"),
        "TIME": _scalar_col("double"),
        "UVW": _array_col("double", 1),
        "DATA": _array_col("complex", 2),
        "MODEL_DATA": _array_col("complex", 2),
        "CORRECTED_DATA": _array_col("complex", 2),
        "FLAG": _array_col("boolean", 2),
        "FLAG_ROW": _scalar_col("boolean"),
    }
    t = table()
    assert t.create(ms, desc, nrow=nrow)
    t.putcol("DATA_DESC_ID", np.array([r[0] for r in rows], dtype=np.int32))
    t.putcol("FIELD_ID", np.array([r[1] for r in rows], dtype=np.int32))
    t.putcol("ANTENNA1", np.array([r[2] for r in rows], dtype=np.int32))
    t.putcol("ANTENNA2", np.array([r[3] for r in rows], dtype=np.int32))
    t.putcol("SCAN_NUMBER", np.array([r[4] for r in rows], dtype=np.int32))
    t.putcol("TIME", np.array([r[5] for r in rows], dtype=np.float64))
    t.putcol("FLAG_ROW", np.zeros(nrow, dtype=bool))
    for i, r in enumerate(rows):
        spw_id, pol_id = dd_specs[r[0]]
        nchan = len(spw_freqs[spw_id])
        ncorr = len(pol_corr_types[pol_id])
        t.putcell("UVW", i, np.array([max_uv_m if i == 0 else 200.0, 0.0, 0.0], dtype=np.float64))
        t.putcell("DATA", i, np.full((ncorr, nchan), 5.0 + 0.0j, dtype=np.complex64))
        t.putcell("MODEL_DATA", i, np.full((ncorr, nchan), model_val + 0.0j, dtype=np.complex64))
        t.putcell("CORRECTED_DATA", i, np.full((ncorr, nchan), corr_val + 0.0j, dtype=np.complex64))
        t.putcell("FLAG", i, np.zeros((ncorr, nchan), dtype=bool))
    t.close()

    ta = table()
    assert ta.create(
        f"{ms}/ANTENNA",
        {"NAME": _scalar_col("string"), "DISH_DIAMETER": _scalar_col("double")},
        nrow=len(ant_names),
    )
    ta.putcol("NAME", list(ant_names))
    ta.putcol("DISH_DIAMETER", np.full(len(ant_names), 25.0, dtype=np.float64))
    ta.close()

    tf = table()
    assert tf.create(f"{ms}/FIELD", {"NAME": _scalar_col("string")}, nrow=1)
    tf.putcol("NAME", ["3C138"])
    tf.close()

    tdd = table()
    assert tdd.create(
        f"{ms}/DATA_DESCRIPTION",
        {"SPECTRAL_WINDOW_ID": _scalar_col("int"), "POLARIZATION_ID": _scalar_col("int")},
        nrow=len(dd_specs),
    )
    tdd.putcol("SPECTRAL_WINDOW_ID", np.array([s for s, _ in dd_specs], dtype=np.int32))
    tdd.putcol("POLARIZATION_ID", np.array([p for _, p in dd_specs], dtype=np.int32))
    tdd.close()

    tp = table()
    assert tp.create(
        f"{ms}/POLARIZATION",
        {"CORR_TYPE": _array_col("int", 1)},
        nrow=len(pol_corr_types),
    )
    for pi, ct in enumerate(pol_corr_types):
        tp.putcell("CORR_TYPE", pi, np.array(ct, dtype=np.int32))
    tp.close()

    tsw = table()
    assert tsw.create(
        f"{ms}/SPECTRAL_WINDOW",
        {"CHAN_FREQ": _array_col("double", 1), "CHAN_WIDTH": _array_col("double", 1)},
        nrow=len(spw_freqs),
    )
    for si, cf in enumerate(spw_freqs):
        cw = np.full(cf.shape, float(np.median(np.abs(np.diff(cf)))), dtype=np.float64)
        tsw.putcell("CHAN_FREQ", si, np.asarray(cf, dtype=np.float64))
        tsw.putcell("CHAN_WIDTH", si, cw)
    tsw.close()
    return ms_dir


def test_eval_dag_forbids_viz_matplotlib_encoder_flagger():
    eval_dir = Path(__file__).resolve().parents[1] / "src" / "visibility_tokenizer" / "eval"
    forbidden = ("viz", "matplotlib", "encoder", "flagger")
    for py_file in sorted(eval_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not (alias.name == bad or alias.name.startswith(f"{bad}.") or f".{bad}" in alias.name), (
                            f"{py_file.name} imports forbidden module {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not (node.module == bad or node.module.startswith(f"{bad}.") or f".{bad}" in node.module), (
                        f"{py_file.name} imports from forbidden module {node.module!r}"
                    )


def test_spectrum_variable_nchan_and_bandpass_smoothness(tmp_path):
    # MeerKAT COSMOS-like variable nchan: [59, 63]
    widths = [59, 63]
    n_tot = sum(widths)
    em = edge_mask(n_tot, trim_edge=4, spw_nchan=widths)
    assert em[:4].all() and em[55:59].all()
    assert em[59:63].all() and em[118:122].all()
    assert not em[4:55].any() and not em[63:118].any()

    freq = np.linspace(0.9, 1.67, n_tot)
    model = np.full(n_tot, 10.0)
    vistok = np.full(n_tot, 10.0)
    # Put huge edge spikes that must be trimmed away
    vistok[0] = 999.0
    vistok[58] = 999.0
    vistok[59] = 999.0
    vistok[-1] = 999.0
    # Put one interior 5% deviation
    vistok[30] = 10.5

    npz = tmp_path / "spectra.npz"
    np.savez(npz, freq=freq, model=model, spw_nchan=np.array(widths), vistok=vistok)
    rep = spectrum_metrics(npz, trim_edge=4)
    m = rep["vistok"]
    assert m["n_valid_channels"] == n_tot - 16
    assert abs(m["ratio_median"] - 1.0) < 1e-12
    assert m["ratio_mad"] == 0.0
    assert abs(m["ratio_furthest"] - 1.05) < 1e-12
    assert abs(m["furthest_dev"] - 0.05) < 1e-12

    # Bandpass smoothness: linear ramp -> 0; injected RFI bump -> large RMS
    smooth_bp = np.linspace(1.0, 2.0, 64).astype(np.complex128)
    assert bandpass_smoothness_rms(smooth_bp) < 1e-12
    bumpy_bp = smooth_bp.copy()
    bumpy_bp[32] += 0.5
    assert bandpass_smoothness_rms(bumpy_bp) > 0.03


def test_calibrate_masks_setjy_upfront_and_fault_isolation(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ms = _make_eval_ms(
        scratch / "cal.ms",
        rows=[
            (0, 0, 0, 1, 1, 100.0),
            (0, 0, 0, 2, 1, 100.0),
            (1, 0, 0, 1, 1, 100.0),
            (1, 0, 0, 2, 1, 100.0),
        ],
        dd_specs=[(1, 0), (0, 0)],
        spw_freqs=[np.linspace(1.0e9, 1.1e9, 16), np.linspace(1.2e9, 1.3e9, 12)],
        pol_corr_types=[[5, 6, 7, 8]],
    )

    events: list[str] = []

    def fake_setjy(ms_arg, field, **kwargs):
        events.append("setjy")

    def fake_kbg(ms_arg, field, refant, gain_solint, out_dir, label, **kwargs):
        events.append(f"kbg:{label}")
        if label == "rflag":
            raise RuntimeError("empty caltable (all flagged)")
        if label == "aoflagger":
            raise ValueError("singular solve")
        return ("k", "b", "g")

    def fake_flagdata(**kwargs):
        return {}

    import visibility_tokenizer.eval.calibrate as cal_mod

    monkeypatch.setattr(cal_mod, "run_setjy", fake_setjy)
    monkeypatch.setattr(cal_mod, "run_kbg_chain", fake_kbg)
    monkeypatch.setattr(cal_mod, "_flagdata", fake_flagdata)

    m_ok = {0: np.zeros((2, 2, 12), dtype=bool), 1: np.zeros((2, 2, 16), dtype=bool)}
    results, spectra_path = calibrate_masks(
        ms,
        0,
        {"none": None, "rflag": m_ok, "aoflagger": m_ok, "vistok": m_ok},
        refant="ea01",
        out_dir=tmp_path / "cal_out",
        trim_edge=2,
        allow_prefix=scratch,
    )

    # setjy ran ONCE upfront before any kbg call
    assert events[0] == "setjy"
    assert events.count("setjy") == 1
    assert set(results.keys()) == {"none", "rflag", "aoflagger", "vistok"}
    assert results["none"].ok is True
    assert results["rflag"].ok is False and "empty caltable" in (results["rflag"].error or "")
    assert results["aoflagger"].ok is False and "singular solve" in (results["aoflagger"].error or "")
    assert results["vistok"].ok is True
    assert results["vistok"].pre_cal is not None and results["vistok"].pre_cal.all_corr_pct is not None
    assert abs((results["vistok"].ratio_median or 0.0) - 1.0) < 1e-6
    assert spectra_path.exists()
    # Round-trip JSON check
    reloaded = CalibrationResult.read_json(tmp_path / "cal_out" / "cal_vistok.json")
    assert reloaded.ok is True


def test_imaging_geometry_fixes_all_stage3_defects(tmp_path):
    # Non-identity DDID->SPW: DD 0 -> SPW 1 (1.0..1.5 GHz, wide), DD 1 -> SPW 0 (1.95..2.00 GHz, narrow)
    ms = _make_eval_ms(
        tmp_path / "img.ms",
        rows=[
            (0, 0, 0, 1, 1, 100.0),
            (1, 0, 0, 1, 1, 100.0),
        ],
        dd_specs=[(1, 0), (0, 0)],
        spw_freqs=[
            np.linspace(1.95e9, 2.00e9, 16),  # SPW 0: narrowband
            np.linspace(1.00e9, 1.50e9, 16),  # SPW 1: wideband
        ],
        pol_corr_types=[[5, 6, 7, 8]],
        max_uv_m=1000.0,
    )

    # Full band (DD 0 + DD 1): f_max ~ 2.00 GHz, wide frac_bw > 0.2 -> mtmfs nterms=2
    g_full = derive_imaging_geometry(ms, 0, dd_ids=[0, 1])
    assert g_full["spw_ids"] == [1, 0]
    assert g_full["deconvolver"] == "mtmfs" and g_full["nterms"] == 2
    # Cell MUST come from f_max (~2.0 GHz), not center_freq (~1.5 GHz)
    f_max_hz = g_full["f_max_ghz"] * 1e9
    expected_cell = round_sig(((C_MPS / f_max_hz) / 1000.0) * RAD_TO_ARCSEC / 4.0, 2)
    assert g_full["cell_arcsec"] == expected_cell

    # Narrowband subset (DD 1 -> SPW 0, 1.95..2.00 GHz, frac_bw ~ 0.025 <= 0.20) -> hogbom, nterms=1
    g_narrow = derive_imaging_geometry(ms, 0, dd_ids=[1])
    assert g_narrow["spw_ids"] == [0]
    assert g_narrow["frac_bw"] < 0.05
    assert g_narrow["deconvolver"] == "hogbom" and g_narrow["nterms"] == 1

    # measure_image_stats: synthetic point source + Gaussian noise
    rng = np.random.default_rng(0)
    img = rng.normal(0.0, 0.01, size=(128, 128))
    img[64, 64] = 10.0
    res = rng.normal(0.0, 0.01, size=(128, 128))
    st = measure_image_stats(
        img,
        res,
        {"major_arcsec": 4.0, "minor_arcsec": 3.0},
        cell_arcsec=1.0,
        label="test",
        geom=g_narrow,
        model_flux_jy=10.0,
        ref_bandwidth_ghz=g_full["bandwidth_ghz"],
    )
    assert isinstance(st, ImageStats)
    assert st.ok is True
    assert abs((st.peak_jy_beam or 0.0) - 10.0) < 0.05
    assert 0.005 < (st.off_source_rms_jy_beam or 0.0) < 0.02
    assert (st.dynamic_range or 0.0) > 500.0
    assert st.norm_thermal_rms_jy_beam is not None
    assert st.norm_thermal_rms_jy_beam < (st.off_source_rms_jy_beam or 1.0)


def test_rescued_pixels_and_band_evaluation(tmp_path):
    # Pure-NumPy rescued pixel evaluation + B(nu) smoothness non-circularity check
    nrow, npol, nchan = 4, 2, 20
    mv = np.zeros((nrow, npol, nchan), dtype=bool)
    mb = np.zeros((nrow, npol, nchan), dtype=bool)
    # Comparator flags channels 10..15 completely; vistok keeps them!
    mb[:, :, 10:16] = True
    r_px = compute_rescued_mask(mv, mb)
    assert int(r_px.sum()) == nrow * npol * 6

    freqs = np.linspace(1.0, 2.0, nchan)
    r_ch, wins = find_rescued_channels(mv, mb, freqs)
    assert r_ch[10:16].all() and not r_ch[:10].any()
    assert len(wins) == 1

    # Smooth bandpass vs bumpy rescued bandpass
    bp = np.ones((2, 3, nchan), dtype=np.complex128)
    px = evaluate_rescued_pixels(
        {0: mv},
        {0: mb},
        post_cal_flags={0: np.zeros_like(mv)},
        corrected_abs={0: np.full((nrow, npol, nchan), 10.1, dtype=np.float32)},
        model_abs={0: np.full((nrow, npol, nchan), 10.0, dtype=np.float32)},
        bp_gains_by_spw={0: bp},
        chan_freqs_ghz={0: freqs},
    )
    assert px["rescued_pixel_count"] == nrow * npol * 6
    assert abs(px["rescued_survival_pct"] - 100.0) < 1e-9
    assert abs(px["rescued_ratio_median"] - 1.01) < 1e-5
    assert px["bp_smoothness_rescued_rms"] < 1e-12

    # End-to-end evaluate_rescued_band on synthetic MS (run_imaging=False)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ms = _make_eval_ms(
        scratch / "resc.ms",
        rows=[(0, 0, 0, 1, 1, 100.0 + i * 10.0) for i in range(nrow)],
        dd_specs=[(0, 0)],
        spw_freqs=[freqs * 1e9],
        pol_corr_types=[[5, 6, 7, 8]],
        corr_val=10.2,
        model_val=10.0,
    )
    rep = evaluate_rescued_band(
        ms,
        0,
        {0: mv},
        {0: mb},
        comparator_label="rflag",
        out_dir=tmp_path / "resc_out",
        run_imaging=False,
        allow_prefix=scratch,
    )
    assert isinstance(rep, RescuedReport)
    assert rep.rescued_pixel_count == nrow * npol * 6
    assert abs((rep.rescued_survival_pct or 0.0) - 100.0) < 1e-9
    assert abs((rep.rescued_ratio_median or 0.0) - 1.02) < 1e-5
    assert (tmp_path / "resc_out" / "rescued_report_rflag.json").exists()


def test_rescued_channels_have_no_whole_spw_fallback():
    # Comparator flags scattered pixels (< comp_flag_thresh) in a clean SPW. That SPW
    # must contribute no "rescued" channels and keep its "shared" channels.
    nrow, npol, nchan = 10, 2, 8
    mv = np.zeros((nrow, npol, nchan), dtype=bool)
    mb = np.zeros((nrow, npol, nchan), dtype=bool)
    mb[0, 0, :] = True  # 1 of 20 (row, pol) per channel -> 5% flagged by comparator
    px = evaluate_rescued_pixels({0: mv}, {0: mb})
    assert px["rescued_pixel_count"] == nchan
    assert not px["rescued_ch_by_spw"][0].any()
    assert px["shared_ch_by_spw"][0].all()
    assert 0 not in px["rescued_spw_chans"]


def test_comparator_full_image_uses_own_mask_and_calibration(tmp_path, monkeypatch):
    # The comparator image must not inherit the vistok mask from the post-cal FLAG,
    # must re-apply the comparator's tables, and must restore vistok afterwards.
    import visibility_tokenizer.eval.rescued as resc

    nrow, npol, nchan = 4, 2, 20
    mv = np.zeros((nrow, npol, nchan), dtype=bool)
    mb = np.zeros((nrow, npol, nchan), dtype=bool)
    mv[:, :, 0:4] = True  # vistok-only flags
    mb[:, :, 10:16] = True  # comparator-only flags
    freqs = np.linspace(1.0, 2.0, nchan)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ms = _make_eval_ms(
        scratch / "resc_img.ms",
        rows=[(0, 0, 0, 1, 1, 100.0 + i * 10.0) for i in range(nrow)],
        dd_specs=[(0, 0)],
        spw_freqs=[freqs * 1e9],
        pol_corr_types=[[5, 6, 7, 8]],
        corr_val=10.2,
        model_val=10.0,
    )
    # MS holds the vistok post-cal state: FLAG contains the vistok mask.
    from casatools import table

    t = table()
    t.open(str(ms), nomodify=False)
    fl = np.zeros((4, nchan), dtype=bool)
    fl[0, 0:4] = True
    fl[3, 0:4] = True
    for i in range(nrow):
        t.putcell("FLAG", i, fl)
    t.close()

    calls: list[tuple[str, Any]] = []

    def fake_apply(ms_str, masks, **kw):
        calls.append(("mask", {int(k): np.asarray(v).copy() for k, v in masks.items()}))

    def fake_applycal(ms_str, field, tabs):
        calls.append(("applycal", tuple(str(p) for p in tabs)))

    def fake_tclean(ms_str, field, out, *, label, **kw):
        calls.append(("tclean", label))
        return ImageStats(label=label, ok=True, off_source_rms_jy_beam=1.0, dynamic_range=1.0), None

    monkeypatch.setattr(resc, "apply_mask_to_ms", fake_apply)
    monkeypatch.setattr(resc, "_applycal_tables", fake_applycal)
    monkeypatch.setattr(resc, "run_tclean_image", fake_tclean)
    monkeypatch.setattr(
        resc,
        "derive_imaging_geometry",
        lambda *a, **k: {"bandwidth_ghz": 1.0, "cell_arcsec": 1.0, "imsize": 64},
    )

    # Without table sets the comparator image is refused, not faked.
    rep = evaluate_rescued_band(
        ms, 0, {0: mv}, {0: mb}, comparator_label="rflag",
        out_dir=tmp_path / "o1", allow_prefix=scratch,
    )
    assert rep.comparator_full_image is not None and not rep.comparator_full_image.ok
    assert not any(c == ("tclean", "rflag_full") for c in calls)

    calls.clear()
    vt = ("v.K", "v.B", "v.G")
    ct = ("c.K", "c.B", "c.G")
    rep = evaluate_rescued_band(
        ms, 0, {0: mv}, {0: mb}, comparator_label="rflag",
        out_dir=tmp_path / "o2", allow_prefix=scratch,
        vistok_caltables=vt, comparator_caltables=ct,
    )
    assert rep.comparator_full_image is not None and rep.comparator_full_image.ok
    i_tc = calls.index(("tclean", "rflag_full"))
    kind, comp_masks = calls[i_tc - 2]
    assert kind == "mask"
    assert np.array_equal(comp_masks[0], mb)  # no vistok flags leak in
    assert calls[i_tc - 1] == ("applycal", ct)
    assert calls[-1] == ("applycal", vt)  # vistok CORRECTED restored
