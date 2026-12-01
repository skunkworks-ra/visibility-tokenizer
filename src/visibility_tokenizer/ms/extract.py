"""Streaming per-field native Measurement Set visibility extraction.

Writes `manifest.json`, `field_data.json`, `spw{dd}_vis.npy`, `spw{dd}_flag.npy`,
`spw{dd}_meta.npz`, and `flag_cmd.npz`, and returns a `FieldData` contract.
Zero `sys.path` hacks; lazy-imports `casatools`.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import FieldData

from .conventions import baseline_query, keep_corr_indices
from .io import (
    dd_to_spw_map,
    ms_antenna_names,
    ms_chan_freq,
    ms_corr_names,
    ms_dd_ids,
    ms_fields,
)


def _casatools_table() -> Any:
    from casatools import table

    return table()


class RowMeta:
    """Per-row geometry and scan metadata from `msmetadata` and `measures`.

    Falls back cleanly when optional subtables are absent (e.g. minimal synthetic MSs).
    """

    def __init__(self, ms: str | Path) -> None:
        ms_str = str(ms)
        self.md: Any = None
        self.me: Any = None
        self.qa: Any = None
        self.ant_names: list[str] = ms_antenna_names(ms_str)
        self.nant: int = len(self.ant_names)
        self.diam: np.ndarray = np.full(self.nant, 25.0, dtype=np.float32)
        self.pos: list[Any] = []
        self.scan_start: dict[int, float] = {}
        self.scan_intent: dict[int, str] = {}
        self._azel: dict[tuple[int, float], np.ndarray] = {}
        try:
            from casatools import measures, msmetadata, quanta

            md = msmetadata()
            md.open(ms_str)
            self.md = md
            self.me, self.qa = measures(), quanta()
            self.nant = int(md.nantennas())
            self.ant_names = list(md.antennanames())
            self.diam = np.array(
                [md.antennadiameter(a)["value"] for a in range(self.nant)],
                dtype=np.float32,
            )
            self.pos = [md.antennaposition(a) for a in range(self.nant)]
            for sc in md.scannumbers():
                self.scan_start[int(sc)] = float(np.min(md.timesforscan(sc)))
                self.scan_intent[int(sc)] = ",".join(sorted(md.intentsforscan(sc)))
        except Exception:
            if self.md is not None:
                try:
                    self.md.close()
                except Exception:
                    pass
                self.md = None
            if (Path(ms_str) / "ANTENNA").exists():
                ta = _casatools_table()
                ta.open(f"{ms_str}/ANTENNA")
                try:
                    if "DISH_DIAMETER" in ta.colnames() and ta.nrows():
                        self.diam = np.asarray(ta.getcol("DISH_DIAMETER"), dtype=np.float32)
                finally:
                    ta.close()

    def baseband(self, spw_id: int) -> int:
        if self.md is not None:
            try:
                return int(self.md.baseband(int(spw_id)))
            except Exception:
                return 0
        return 0

    def azel(self, field: int, t: float) -> np.ndarray:
        k = (int(field), float(t))
        if k not in self._azel:
            n = max(self.nant, 1)
            out = np.zeros((n, 2), dtype=np.float32)
            if self.md is not None and self.me is not None and self.qa is not None:
                try:
                    d = self.md.phasecenter(int(field))
                    self.me.doframe(self.me.epoch("UTC", self.qa.quantity(float(t), "s")))
                    for a in range(self.nant):
                        self.me.doframe(self.pos[a])
                        m = self.me.measure(d, "AZEL")
                        out[a] = m["m0"]["value"], m["m1"]["value"]
                except Exception:
                    out[:, 1] = np.float32(np.pi / 4.0)
            else:
                out[:, 1] = np.float32(np.pi / 4.0)
            self._azel[k] = out
        return self._azel[k]

    def rows(
        self,
        time_col: np.ndarray,
        scan_col: np.ndarray,
        field_col: np.ndarray,
        ant1_col: np.ndarray,
        ant2_col: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n = len(time_col)
        az = np.zeros((n, 2), dtype=np.float32)
        el = np.zeros((n, 2), dtype=np.float32)
        for f, t in set(zip(field_col.tolist(), time_col.tolist())):
            m = (field_col == f) & (time_col == t)
            ae = self.azel(int(f), float(t))
            az[m, 0], el[m, 0] = ae[ant1_col[m], 0], ae[ant1_col[m], 1]
            az[m, 1], el[m, 1] = ae[ant2_col[m], 0], ae[ant2_col[m], 1]
        scan_mins = {
            int(sc): float(np.min(time_col[scan_col == sc])) for sc in np.unique(scan_col)
        }
        start = np.array(
            [self.scan_start.get(int(s), scan_mins[int(s)]) for s in scan_col],
            dtype=np.float64,
        )
        return {"t_scan": (time_col - start).astype(np.float32), "az": az, "el": el}

    def intent_for(self, sc: int) -> str:
        return self.scan_intent.get(int(sc), "")

    def close(self) -> None:
        if self.md is not None:
            self.md.close()
            self.md = None


def read_flag_cmd(ms: str | Path) -> dict[str, np.ndarray]:
    """Read `FLAG_CMD` subtable as an interval ledger (never expanded to pixels)."""
    ms_path = Path(ms)
    empty = {k: np.array([]) for k in ("kind", "ant", "t0", "t1", "spw", "reason", "applied")}
    if not (ms_path / "FLAG_CMD").exists():
        return empty
    t = _casatools_table()
    t.open(str(ms_path / "FLAG_CMD"))
    try:
        n = int(t.nrows())
        if n == 0:
            return empty
        cmd = t.getcol("COMMAND")
        reason = t.getcol("REASON")
        applied = t.getcol("APPLIED")
    finally:
        t.close()

    from casatools import quanta

    names = ms_antenna_names(ms_path)
    qa = quanta()

    def _sec(s: str) -> float:
        return float(qa.convert(qa.quantity(s), "s")["value"])

    out: dict[str, list[Any]] = {
        k: [] for k in ("kind", "ant", "t0", "t1", "spw", "reason", "applied")
    }
    for c, r, a in zip(cmd, reason, applied):
        mode_m = re.search(r"mode='([^']*)'", c)
        mode = mode_m.group(1) if mode_m else ""
        ant_m = re.search(r"antenna='([^'&]*)", c)
        tr_m = re.search(r"timerange='([^~']*)~([^']*)'", c)
        spw_m = re.search(r"spw='([^']*)'", c)
        if mode not in ("", "manual"):
            kind = "algorithm"
        elif tr_m:
            kind = "interval"
        else:
            kind = "manual"
        out["kind"].append(kind)
        out["ant"].append(
            names.index(ant_m.group(1)) if ant_m and ant_m.group(1) in names else -1
        )
        out["t0"].append(_sec(tr_m.group(1)) if tr_m else -np.inf)
        out["t1"].append(_sec(tr_m.group(2)) if tr_m else np.inf)
        out["spw"].append(spw_m.group(1) if spw_m else "")
        out["reason"].append(r if r else (mode or "manual"))
        out["applied"].append(bool(a))
    return {k: np.array(v) for k, v in out.items()}


def extract_field_native(
    ms: str | Path,
    out_dir: str | Path,
    *,
    field: int = 0,
    data_column: str = "DATA",
    dd_ids: Sequence[int] | None = None,
    chunk: int = 20_000,
) -> FieldData:
    """Stream per-field native parallel-hand visibilities from `ms` into `out_dir`.

    Writes:
      - `spw{dd}_vis.npy`: `(nrow, npol, nchan)` complex64
      - `spw{dd}_flag.npy`: `(nrow, npol, nchan)` bool (`FLAG_ROW`-aware)
      - `spw{dd}_meta.npz`: per-row metadata (`time`, `ant1`, `ant2`, `scan`,
        `field`, `uvw`, `chan_freq`, `keep_corr`, `t_scan`, `az`, `el`,
        `ant_diameter`, `ant_names`, `corr_names`, `scan_intent`, `scan_ids`, `bbc`)
      - `flag_cmd.npz`
      - `manifest.json`
      - `field_data.json` (`FieldData` contract)

    Returns `FieldData`.
    """
    ms_path = Path(ms).resolve()
    ms_str = str(ms_path)
    outdir = Path(out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    field_i = int(field)
    fields_info = ms_fields(ms_str)
    field_name = f"field{field_i}"
    for fi in fields_info:
        if fi["field_id"] == field_i:
            field_name = str(fi["field_name"])
            break

    target_dds = (
        ms_dd_ids(ms_str, field=field_i)
        if dd_ids is None
        else [int(d) for d in dd_ids]
    )
    dd_spw = dd_to_spw_map(ms_str, target_dds)

    rm = RowMeta(ms_str)
    manifest: dict[str, dict[str, Any]] = {}
    extracted_dds: list[int] = []
    nchan_per_dd: dict[int, int] = {}
    nrows_per_dd: dict[int, int] = {}
    npol_out: int | None = None
    corr_names_out: list[str] = []

    try:
        for dd in target_dds:
            t0 = time.time()
            t = _casatools_table()
            t.open(ms_str)
            sub = None
            try:
                sub = t.query(baseline_query(dd, field=field_i))
                nrow = int(sub.nrows())
                if nrow == 0:
                    continue
                cell = sub.getcell(data_column, 0)
                ncorr, n_chan = int(cell.shape[0]), int(cell.shape[1])
                keep = keep_corr_indices(ncorr)
                npol = len(keep)
                if npol_out is None:
                    npol_out = npol
                    corr_names_out = ms_corr_names(ms_str, dd)

                vis = np.lib.format.open_memmap(
                    outdir / f"spw{dd}_vis.npy",
                    mode="w+",
                    dtype=np.complex64,
                    shape=(nrow, npol, n_chan),
                )
                flag = np.lib.format.open_memmap(
                    outdir / f"spw{dd}_flag.npy",
                    mode="w+",
                    dtype=bool,
                    shape=(nrow, npol, n_chan),
                )
                has_flag_row = "FLAG_ROW" in sub.colnames()

                for lo in range(0, nrow, int(chunk)):
                    k = min(int(chunk), nrow - lo)
                    d = sub.getcol(data_column, lo, k)[keep]  # (npol, nchan, k)
                    vis[lo : lo + k] = np.transpose(d, (2, 0, 1)).astype(np.complex64)
                    f = sub.getcol("FLAG", lo, k)[keep]
                    f_arr = np.transpose(np.asarray(f, dtype=bool), (2, 0, 1))
                    if has_flag_row:
                        fr = np.asarray(sub.getcol("FLAG_ROW", lo, k), dtype=bool)
                        f_arr = f_arr | fr[:, None, None]
                    flag[lo : lo + k] = f_arr
                vis.flush()
                flag.flush()

                uvw = (
                    sub.getcol("UVW").T.astype(np.float32)
                    if "UVW" in sub.colnames()
                    else np.zeros((nrow, 3), dtype=np.float32)
                )
                scan_col = (
                    sub.getcol("SCAN_NUMBER").astype(np.int32)
                    if "SCAN_NUMBER" in sub.colnames()
                    else np.zeros(nrow, dtype=np.int32)
                )
                meta: dict[str, Any] = {
                    "time": sub.getcol("TIME").astype(np.float64),
                    "ant1": sub.getcol("ANTENNA1").astype(np.int16),
                    "ant2": sub.getcol("ANTENNA2").astype(np.int16),
                    "scan": scan_col,
                    "field": sub.getcol("FIELD_ID").astype(np.int16),
                    "uvw": uvw,
                    "chan_freq": ms_chan_freq(ms_str, dd),
                    "keep_corr": np.array(keep, dtype=np.int32),
                }
                meta.update(
                    rm.rows(
                        meta["time"],
                        meta["scan"],
                        meta["field"],
                        meta["ant1"],
                        meta["ant2"],
                    )
                )
                meta["ant_diameter"] = rm.diam
                meta["ant_names"] = np.array(rm.ant_names, dtype=str)
                meta["corr_names"] = np.array(ms_corr_names(ms_str, dd), dtype=str)
                meta["scan_ids"] = np.unique(meta["scan"])
                meta["scan_intent"] = np.array(
                    [rm.intent_for(int(sc)) for sc in meta["scan_ids"]]
                )
                meta["bbc"] = np.int16(rm.baseband(dd_spw[dd]))
                np.savez_compressed(outdir / f"spw{dd}_meta.npz", **meta)

                elapsed = time.time() - t0
                extracted_dds.append(dd)
                nchan_per_dd[dd] = n_chan
                nrows_per_dd[dd] = nrow
                manifest[str(dd)] = {
                    "spw_id": int(dd_spw[dd]),
                    "nrow": nrow,
                    "npol": npol,
                    "n_chan": n_chan,
                    "ncorr": ncorr,
                    "seconds": round(elapsed, 3),
                    "gb": round(vis.nbytes / 1e9, 6),
                    "flagged": float(flag.mean()),
                }
            finally:
                if sub is not None:
                    sub.close()
                t.close()
    finally:
        ant_names = list(rm.ant_names)
        rm.close()

    fc = read_flag_cmd(ms_str)
    np.savez(outdir / "flag_cmd.npz", **fc)
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    field_data = FieldData(
        field_id=field_i,
        field_name=field_name,
        native_dir=str(outdir.resolve()),
        dd_ids=tuple(extracted_dds),
        dd_to_spw={dd: int(dd_spw[dd]) for dd in extracted_dds},
        nchan_per_dd=nchan_per_dd,
        nrows_per_dd=nrows_per_dd,
        npol=int(npol_out or 0),
        corr_names=tuple(corr_names_out),
        ant_names=tuple(ant_names),
        ms_path=ms_str,
    )
    field_data.write_json(outdir / "field_data.json")
    return field_data


__all__ = [
    "RowMeta",
    "extract_field_native",
    "read_flag_cmd",
]
