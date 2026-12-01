"""Tier 3 tests for `visibility_tokenizer.baselines.aoflagger` (runs in `bench` env)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("aoflagger")

from visibility_tokenizer.baselines import (
    resolve_strategy,
    run_aoflagger,
    run_aoflagger_on_arrays,
)
from visibility_tokenizer.contracts import MaskSet
from visibility_tokenizer.ms import extract_field_native


def test_resolve_strategy_aliases():
    g = resolve_strategy("generic-default")
    assert g["resolved_name"] == "generic-default.lua"
    assert Path(g["resolved_path"]).is_file()
    assert g["fallback_used"] is False

    v = resolve_strategy("vla-default")
    assert v["resolved_name"] == "jvla-default.lua"
    assert Path(v["resolved_path"]).is_file()
    assert v["fallback_used"] is False

    m = resolve_strategy("meerkat-default")
    assert Path(m["resolved_path"]).is_file()
    # Either native meerkat-default.lua or explicit generic fallback
    assert m["resolved_name"] in ("meerkat-default.lua", "generic-default.lua")

    with pytest.raises(FileNotFoundError):
        resolve_strategy("definitely-not-a-real-strategy-xyz")


def test_aoflagger_splits_by_scan_baseline_premasks_zeros_and_catches_rfi():
    rng = np.random.default_rng(42)
    n_time = 24
    n_chan = 64
    npol = 2

    # Build 2 scans x 2 baselines = 4 independent (scan, baseline) groups
    vis_parts = []
    time_parts = []
    a1_parts = []
    a2_parts = []
    scan_parts = []

    for sc in (1, 2):
        for a1, a2 in ((0, 1), (0, 2)):
            # Clean thermal continuum around 1.0 + 0j
            v = (1.0 + 0.05 * (rng.standard_normal((n_time, npol, n_chan)) + 1j * rng.standard_normal((n_time, npol, n_chan)))).astype(np.complex64)
            # Inject strong narrowband RFI spike on channels 30..32 in scan 1, baseline (0,1) only
            if sc == 1 and (a1, a2) == (0, 1):
                v[:, :, 30:33] += 50.0 + 25.0j
            # Inject exact zeros (dead integration) on time index 0 of scan 2, baseline (0,2)
            if sc == 2 and (a1, a2) == (0, 2):
                v[0, :, :] = 0.0 + 0.0j
            vis_parts.append(v)
            time_parts.append(np.arange(n_time, dtype=np.float64) * 10.0 + sc * 1000.0)
            a1_parts.append(np.full(n_time, a1, dtype=np.int64))
            a2_parts.append(np.full(n_time, a2, dtype=np.int64))
            scan_parts.append(np.full(n_time, sc, dtype=np.int64))

    vis = np.concatenate(vis_parts, axis=0)
    time = np.concatenate(time_parts)
    ant1 = np.concatenate(a1_parts)
    ant2 = np.concatenate(a2_parts)
    scan = np.concatenate(scan_parts)

    # Shuffle rows to verify grouping + time sorting restores exact row alignment
    perm = rng.permutation(len(time))
    mask_shuf, info = run_aoflagger_on_arrays(
        vis[perm], time[perm], ant1[perm], ant2[perm], scan[perm], strategy="generic-default"
    )
    assert info["n_scan_baseline_groups"] == 4
    inv_perm = np.argsort(perm)
    mask = mask_shuf[inv_perm]

    # Group 0: scan 1, bl (0,1) -> RFI channels 30..32 MUST be flagged, clean channels mostly kept
    g0 = mask[:n_time]
    assert g0[:, :, 30:33].mean() > 0.8
    assert g0[:, :, :20].mean() < 0.25

    # Group 3: scan 2, bl (0,2) -> exact zeros at t=0 MUST be flagged
    g3 = mask[3 * n_time : 4 * n_time]
    assert g3[0].all()
    assert g3[1:, :, :20].mean() < 0.25


def test_run_aoflagger_on_field_data_and_ms(tmp_path):
    pytest.importorskip("casatools")
    from casatools import table

    def _sc(vt: str) -> dict[str, Any]:
        return {
            "valueType": vt,
            "dataManagerType": "StandardStMan",
            "dataManagerGroup": "SSM",
            "option": 0,
            "maxlen": 0,
            "comment": "",
        }

    def _ac(vt: str, nd: int) -> dict[str, Any]:
        d = _sc(vt)
        d["ndim"] = nd
        return d

    ms_dir = tmp_path / "ao.ms"
    ms = str(ms_dir)
    n_time, n_chan, ncorr = 24, 128, 4
    rng = np.random.default_rng(7)

    t = table()
    assert t.create(
        ms,
        {
            "DATA_DESC_ID": _sc("int"),
            "FIELD_ID": _sc("int"),
            "ANTENNA1": _sc("int"),
            "ANTENNA2": _sc("int"),
            "SCAN_NUMBER": _sc("int"),
            "TIME": _sc("double"),
            "UVW": _ac("double", 1),
            "DATA": _ac("complex", 2),
            "FLAG": _ac("boolean", 2),
        },
        nrow=n_time,
    )
    t.putcol("DATA_DESC_ID", np.zeros(n_time, dtype=np.int32))
    t.putcol("FIELD_ID", np.zeros(n_time, dtype=np.int32))
    t.putcol("ANTENNA1", np.zeros(n_time, dtype=np.int32))
    t.putcol("ANTENNA2", np.ones(n_time, dtype=np.int32))
    t.putcol("SCAN_NUMBER", np.ones(n_time, dtype=np.int32))
    t.putcol("TIME", np.arange(n_time, dtype=np.float64) * 5.0)
    for i in range(n_time):
        t.putcell("UVW", i, np.array([100.0, 50.0, 10.0], dtype=np.float64))
        d = (1.0 + 0.05 * (rng.standard_normal((ncorr, n_chan)) + 1j * rng.standard_normal((ncorr, n_chan)))).astype(np.complex64)
        d[:, 60:63] += 40.0
        t.putcell("DATA", i, d)
        t.putcell("FLAG", i, np.zeros((ncorr, n_chan), dtype=bool))
    t.close()

    ta = table()
    assert ta.create(f"{ms}/ANTENNA", {"NAME": _sc("string")}, nrow=2)
    ta.putcol("NAME", ["ea01", "ea02"])
    ta.close()

    tf = table()
    assert tf.create(f"{ms}/FIELD", {"NAME": _sc("string")}, nrow=1)
    tf.putcol("NAME", ["3C138"])
    tf.close()

    tdd = table()
    assert tdd.create(
        f"{ms}/DATA_DESCRIPTION",
        {"SPECTRAL_WINDOW_ID": _sc("int"), "POLARIZATION_ID": _sc("int")},
        nrow=1,
    )
    tdd.putcol("SPECTRAL_WINDOW_ID", np.array([0], dtype=np.int32))
    tdd.putcol("POLARIZATION_ID", np.array([0], dtype=np.int32))
    tdd.close()

    tp = table()
    assert tp.create(f"{ms}/POLARIZATION", {"CORR_TYPE": _ac("int", 1)}, nrow=1)
    tp.putcell("CORR_TYPE", 0, np.array([5, 6, 7, 8], dtype=np.int32))
    tp.close()

    tsw = table()
    assert tsw.create(f"{ms}/SPECTRAL_WINDOW", {"CHAN_FREQ": _ac("double", 1)}, nrow=1)
    tsw.putcell("CHAN_FREQ", 0, np.linspace(1.0e9, 1.1e9, n_chan))
    tsw.close()

    # 1. Run via FieldData
    fd = extract_field_native(ms, tmp_path / "native", field=0)
    ms_fd = run_aoflagger(fd, tmp_path / "out_fd", strategy="vla-default")
    assert isinstance(ms_fd, MaskSet)
    assert ms_fd.label == "aoflagger"
    assert 0 in ms_fd.spw_files
    assert Path(ms_fd.spw_files[0]).name == "spw0_aoflagger.npy"
    m_fd = np.load(ms_fd.spw_files[0])
    assert m_fd.shape == (n_time, 2, n_chan)
    assert m_fd[:, :, 60:63].mean() > 0.8
    assert m_fd[:, :, :40].mean() < 0.25
    assert ms_fd.accounting is not None and ms_fd.accounting.parallel_hand_total == n_time * 2 * n_chan

    # 2. Run directly on MS
    ms_direct = run_aoflagger(ms, tmp_path / "out_ms", field=0, strategy="vla-default")
    m_direct = np.load(ms_direct.spw_files[0])
    assert np.array_equal(m_fd, m_direct)
