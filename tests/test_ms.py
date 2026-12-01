"""Tier 2 tests for `visibility_tokenizer.ms` (conventions, safety, io, extract, flags)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from visibility_tokenizer.contracts import FieldData, FlagAccounting
from visibility_tokenizer.ms import (
    accounting_from_masks,
    apply_mask_to_ms,
    baseline_query,
    check_scratch_path,
    compute_flag_accounting,
    dd_to_spw_map,
    extract_field_native,
    keep_corr_indices,
    ms_antenna_names,
    ms_chan_freq,
    ms_corr_names,
    ms_dd_ids,
    ms_fields,
    ms_spw_nchan,
    or_mask_into_flag,
    position_in_scan,
    read_flag_snapshot,
    read_flag_version,
    restore_ms_flagbackup,
    save_ms_flagbackup,
    verify_row_alignment,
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


def _make_varshape_ms(
    ms_dir: Path,
    *,
    rows: list[tuple[int, int, int, int, int, float]],
    dd_specs: list[tuple[int, int]],
    spw_freqs: list[np.ndarray],
    pol_corr_types: list[list[int]],
    ant_names: tuple[str, ...] = ("ea01", "ea02", "ea03"),
    field_names: tuple[str, ...] = ("3C138", "TARGET"),
    init_flags: dict[int, np.ndarray] | None = None,
    init_flag_row: list[bool] | None = None,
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
        "FLAG": _array_col("boolean", 2),
    }
    if init_flag_row is not None:
        desc["FLAG_ROW"] = _scalar_col("boolean")

    t = table()
    assert t.create(ms, desc, nrow=nrow)
    t.putcol("DATA_DESC_ID", np.array([r[0] for r in rows], dtype=np.int32))
    t.putcol("FIELD_ID", np.array([r[1] for r in rows], dtype=np.int32))
    t.putcol("ANTENNA1", np.array([r[2] for r in rows], dtype=np.int32))
    t.putcol("ANTENNA2", np.array([r[3] for r in rows], dtype=np.int32))
    t.putcol("SCAN_NUMBER", np.array([r[4] for r in rows], dtype=np.int32))
    t.putcol("TIME", np.array([r[5] for r in rows], dtype=np.float64))
    if init_flag_row is not None:
        t.putcol("FLAG_ROW", np.asarray(init_flag_row, dtype=bool))
    for i, r in enumerate(rows):
        spw_id, pol_id = dd_specs[r[0]]
        nchan = len(spw_freqs[spw_id])
        ncorr = len(pol_corr_types[pol_id])
        t.putcell("UVW", i, np.array([100.0 * (i + 1), 25.0, 5.0], dtype=np.float64))
        t.putcell("DATA", i, np.full((ncorr, nchan), 2.0 + 1.0j, dtype=np.complex64))
        cell = (
            init_flags[i]
            if init_flags is not None and i in init_flags
            else np.zeros((ncorr, nchan), dtype=bool)
        )
        t.putcell("FLAG", i, cell)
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
    assert tf.create(f"{ms}/FIELD", {"NAME": _scalar_col("string")}, nrow=len(field_names))
    tf.putcol("NAME", list(field_names))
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
        {"CHAN_FREQ": _array_col("double", 1), "NUM_CHAN": _scalar_col("int")},
        nrow=len(spw_freqs),
    )
    tsw.putcol("NUM_CHAN", np.array([len(cf) for cf in spw_freqs], dtype=np.int32))
    for si, cf in enumerate(spw_freqs):
        tsw.putcell("CHAN_FREQ", si, np.asarray(cf, dtype=np.float64))
    tsw.close()

    return ms_dir


def test_conventions_pure_numpy():
    assert baseline_query(2) == "DATA_DESC_ID==2 && ANTENNA1!=ANTENNA2"
    assert baseline_query(2, field=1) == "DATA_DESC_ID==2 && ANTENNA1!=ANTENNA2 && FIELD_ID==1"
    assert keep_corr_indices(4) == [0, 3]
    assert keep_corr_indices(2) == [0, 1]
    with pytest.raises(ValueError):
        keep_corr_indices(0)

    fl = np.zeros((4, 6, 3), dtype=bool)
    mask = np.zeros((3, 2, 6), dtype=bool)
    mask[1, 0, 2] = True  # RR flagged -> RL, LR must also be flagged
    out = or_mask_into_flag(fl, mask)
    assert out[0, 2, 1] and out[1, 2, 1] and out[2, 2, 1] and not out[3, 2, 1]
    assert not fl.any()  # original not mutated

    pos = position_in_scan(np.array([1, 1, 1, 2, 2]), np.array([10.0, 10.0, 20.0, 30.0, 40.0]))
    assert np.array_equal(pos, np.array([0, 0, 1, 0, 1]))


def test_check_scratch_path_containment(tmp_path):
    scratch = tmp_path / "scratch"
    sibling = tmp_path / "scratch_evil"
    outside = tmp_path / "science"
    scratch.mkdir()
    sibling.mkdir()
    outside.mkdir()

    ok = scratch / "a.ms"
    ok.mkdir()
    assert check_scratch_path(ok, scratch) == str(ok.resolve())

    bad_sib = sibling / "b.ms"
    bad_sib.mkdir()
    with pytest.raises(PermissionError):
        check_scratch_path(bad_sib, scratch)

    real_sci = outside / "sci.ms"
    real_sci.mkdir()
    link = scratch / "escape.ms"
    link.symlink_to(real_sci)
    with pytest.raises(PermissionError):
        check_scratch_path(link, scratch)


def test_check_scratch_path_defaults_to_the_ms_own_directory(tmp_path):
    ms = tmp_path / "obs.ms"
    ms.mkdir()
    assert check_scratch_path(ms) == str(ms.resolve())
    assert check_scratch_path(ms, None) == str(ms.resolve())
    with pytest.raises(PermissionError):
        check_scratch_path(ms, tmp_path / "elsewhere")


def test_io_metadata_variable_nchan_and_fields(tmp_path):
    # Non-identity DDID -> SPW mapping: DD 0 -> SPW 1 (59 ch), DD 1 -> SPW 0 (63 ch)
    ms = _make_varshape_ms(
        tmp_path / "var.ms",
        rows=[
            (0, 0, 0, 1, 1, 100.0),
            (0, 0, 0, 0, 1, 100.0),  # auto-corr
            (1, 0, 0, 1, 1, 100.0),
            (1, 1, 1, 2, 2, 200.0),
        ],
        dd_specs=[(1, 0), (0, 1)],
        spw_freqs=[
            np.linspace(1.0e9, 1.1e9, 63),
            np.linspace(1.2e9, 1.3e9, 59),
        ],
        pol_corr_types=[[5, 6, 7, 8], [9, 12]],
    )
    assert dd_to_spw_map(ms) == {0: 1, 1: 0}
    assert ms_antenna_names(ms) == ["ea01", "ea02", "ea03"]
    assert ms_corr_names(ms, 0) == ["RR", "LL"]
    assert ms_corr_names(ms, 1) == ["XX", "YY"]
    assert ms_dd_ids(ms, field=0) == [0, 1]
    assert ms_dd_ids(ms, field=1) == [1]

    nch = ms_spw_nchan(ms, [0, 1])
    assert isinstance(nch, np.ndarray)
    assert nch.dtype == np.int64
    assert np.array_equal(nch, np.array([59, 63], dtype=np.int64))
    assert ms_chan_freq(ms, 0).size == 59
    assert ms_chan_freq(ms, 1).size == 63

    flds = ms_fields(ms)
    assert len(flds) == 2
    assert flds[0]["field_name"] == "3C138" and flds[0]["nrows"] == 2
    assert flds[1]["field_name"] == "TARGET" and flds[1]["nrows"] == 1


def test_extract_flags_backup_restore_and_accounting(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ms = _make_varshape_ms(
        scratch / "synth.ms",
        rows=[
            (0, 0, 0, 1, 1, 100.0),
            (0, 0, 0, 2, 1, 100.0),
            (0, 0, 1, 2, 1, 110.0),
            (1, 0, 0, 1, 1, 100.0),
            (1, 0, 0, 2, 1, 100.0),
        ],
        dd_specs=[(1, 0), (0, 0)],
        spw_freqs=[
            np.linspace(1.0e9, 1.1e9, 10),
            np.linspace(1.2e9, 1.3e9, 8),
        ],
        pol_corr_types=[[5, 6, 7, 8]],
        # Row 0 has FLAG_ROW=True despite FLAG cell being all False!
        init_flag_row=[True, False, False, False, False],
    )

    # 1. Native extraction
    native_dir = tmp_path / "native"
    fd = extract_field_native(ms, native_dir, field=0)
    assert isinstance(fd, FieldData)
    assert fd.field_id == 0
    assert fd.dd_ids == (0, 1)
    assert fd.dd_to_spw == {0: 1, 1: 0}
    assert fd.nchan_per_dd == {0: 8, 1: 10}
    assert fd.nrows_per_dd == {0: 3, 1: 2}
    assert (native_dir / "manifest.json").exists()
    assert (native_dir / "spw0_vis.npy").exists()
    assert (native_dir / "spw0_meta.npz").exists()
    # FLAG_ROW=True on row 0 must be folded into extracted spw0_flag.npy
    ext_flag0 = np.load(native_dir / "spw0_flag.npy")
    assert ext_flag0[0].all()
    assert not ext_flag0[1:].any()

    # 2. FLAG_ROW-aware snapshot & accounting (both parallel_hand_pct and all_corr_pct)
    snap0 = read_flag_snapshot(ms, 0, field=0)
    assert snap0 is not None and snap0[0].all() and not snap0[1:].any()

    acc_init = compute_flag_accounting(ms, field=0, label="init")
    assert isinstance(acc_init, FlagAccounting)
    assert acc_init.parallel_hand_pct > 0.0
    assert acc_init.all_corr_pct is not None
    assert acc_init.all_corr_total == 2 * acc_init.parallel_hand_total

    # 3. Backup, apply mask (flagging RR only on row 1, ch 0..3 -> cross-hands carried!), restore
    m0 = np.zeros((3, 2, 8), dtype=bool)
    m0[1, 0, :4] = True
    m1 = np.zeros((2, 2, 10), dtype=bool)
    stats = apply_mask_to_ms(
        ms,
        {0: m0, 1: m1},
        field=0,
        native_dir=native_dir,
        allow_prefix=scratch,
        backup_version="pre_test",
    )
    assert stats[0][0] == 12  # 4 ch x 3 corrs (RR, RL, LR) newly flagged

    acc_after = compute_flag_accounting(ms, field=0, label="after")
    # Parallel hand has 1/2 pols flagged on those 4 ch; all_corr has 3/4 corrs flagged -> all_corr_pct > parallel_hand_pct
    assert acc_after.all_corr_pct is not None
    assert acc_after.all_corr_pct > acc_after.parallel_hand_pct

    # Read saved flag version verified against metadata
    meta0 = np.load(native_dir / "spw0_meta.npz")
    fv0 = read_flag_version(ms, 0, "pre_test", meta0, field=0)
    assert np.array_equal(fv0, snap0)

    # Restore backup and confirm exact rollback
    restore_ms_flagbackup(ms, "pre_test", allow_prefix=scratch)
    snap0_restored = read_flag_snapshot(ms, 0, field=0)
    assert np.array_equal(snap0_restored, snap0)

    # Pure-NumPy accounting_from_masks
    acc_np = accounting_from_masks("vistok", {0: m0, 1: m1})
    assert acc_np.parallel_hand_flagged == 4
    assert acc_np.parallel_hand_total == 3 * 2 * 8 + 2 * 2 * 10

    # Row-alignment mismatch raises ValueError
    bad_meta = {"time": meta0["time"] + 1.0, "ant1": meta0["ant1"], "ant2": meta0["ant2"]}
    from casatools import table

    t = table()
    t.open(str(ms))
    sub = t.query(baseline_query(0, field=0))
    try:
        with pytest.raises(ValueError, match="TIME differs"):
            verify_row_alignment(sub, bad_meta, 0)
    finally:
        sub.close()
        t.close()
