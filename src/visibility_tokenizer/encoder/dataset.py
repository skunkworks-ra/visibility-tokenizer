"""Streaming chunked pol-token visibility dataset and GPU batcher (100% CASA-free).

Builds on :mod:`visibility_tokenizer.encoder.chunking` and
:mod:`visibility_tokenizer.encoder.features`.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .chunking import chunk_spw_slices
from .features import AMP_MODES, continuum_ref, encode_pol_tokens, robust_noise


class GroupBatchSampler:
    """Yields lists of group indices, ``groups_per_batch`` at a time."""

    def __init__(
        self,
        n_groups: int,
        groups_per_batch: int,
        shuffle: bool = True,
        seed: int = 0,
        group_ids: Sequence[int] | None = None,
    ) -> None:
        if groups_per_batch < 1:
            raise ValueError(f"groups_per_batch must be >= 1, got {groups_per_batch}")
        self.n_groups = int(n_groups)
        self.groups_per_batch = int(groups_per_batch)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0
        self._ids = (
            np.asarray(group_ids, dtype=np.int64)
            if group_ids is not None
            else np.arange(self.n_groups, dtype=np.int64)
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self._ids) / self.groups_per_batch)

    def __iter__(self) -> Iterator[list[int]]:
        idx = self._ids.copy()
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(idx)
        for i in range(0, len(idx), self.groups_per_batch):
            yield idx[i : i + self.groups_per_batch].tolist()


def _validate_pos_int(val: object, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    iv = int(val)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


def _take_complex64(
    src: np.ndarray,
    loc: np.ndarray,
    out: torch.Tensor,
) -> None:
    """Read ``src[loc]`` into a pre-allocated complex64 tensor ``out``."""
    if src.dtype == np.complex64:
        np.take(src, loc, axis=0, out=out.numpy(), mode="clip")
    else:
        taken = np.take(src, loc, axis=0, mode="clip")
        out.numpy()[:] = taken.astype(np.complex64, copy=False)


@dataclass(frozen=True)
class _ChunkUnit:
    """One virtual ``(spw, chunk_idx)`` channel slice within a field."""

    spw: int
    chunk_idx: int
    c_start: int
    c_stop: int
    nchan: int
    rank: int
    center_freq: float
    bb_frac: np.ndarray  # (nchan,) float32 in [0, 1]


@dataclass
class _V2Field:
    name: str
    V: dict[int, np.ndarray]  # spw -> memmap (nrow, npol, nchan)
    sigma: float
    ref: float
    chan_width: dict[int, float]  # spw -> Hz
    nchan: dict[int, int]  # spw -> parent SPW channel count
    chunks: list[_ChunkUnit]  # all virtual chunks in ascending frequency rank order
    spw_chunks: dict[int, list[_ChunkUnit]]  # spw -> virtual chunks in chunk_idx order
    bb_frac: dict[int, np.ndarray] | None = None  # spw -> (nchan,) float32 or None


@dataclass
class V2PixelBatch:
    """Dense pol-token batch for training and inference."""

    x: torch.Tensor  # (B, T, S, NB, P, C, 3) float32
    ok: torch.Tensor  # (B, T, S, NB, P, C) bool
    ant_slot: torch.Tensor  # (B, NB, 2) int64
    bl_ok: torch.Tensor  # (B, NB) bool
    rank: torch.Tensor  # (B, S) int64
    t_scan: torch.Tensor  # (B, T) float32
    bl_len: torch.Tensor  # (B, T, NB) float32
    el: torch.Tensor  # (B, T, NB, 2) float32
    nchan: torch.Tensor  # (B, S) int64
    bb_frac: torch.Tensor  # (B, S, C) float32
    spw_ctx: torch.Tensor | None  # (B, T, S_all, NB, P, 3) float32
    spw_ctx_ok: torch.Tensor | None  # (B, T, S_all, NB, P) bool
    spw_ctx_rank: torch.Tensor | None  # (B, S_all) int64
    row: np.ndarray  # (B, T, S, NB) int64, -1 where absent
    chunk_meta: list[list[tuple[int, int, int]]]  # [b][si] -> (spw_id, c_start, c_stop)
    group_ids: list[int]

    def to(
        self,
        device: str | torch.device,
        non_blocking: bool = False,
    ) -> V2PixelBatch:
        return V2PixelBatch(
            x=self.x.to(device, non_blocking=non_blocking),
            ok=self.ok.to(device, non_blocking=non_blocking),
            ant_slot=self.ant_slot.to(device, non_blocking=non_blocking),
            bl_ok=self.bl_ok.to(device, non_blocking=non_blocking),
            rank=self.rank.to(device, non_blocking=non_blocking),
            t_scan=self.t_scan.to(device, non_blocking=non_blocking),
            bl_len=self.bl_len.to(device, non_blocking=non_blocking),
            el=self.el.to(device, non_blocking=non_blocking),
            nchan=self.nchan.to(device, non_blocking=non_blocking),
            bb_frac=self.bb_frac.to(device, non_blocking=non_blocking),
            spw_ctx=(
                self.spw_ctx.to(device, non_blocking=non_blocking)
                if self.spw_ctx is not None
                else None
            ),
            spw_ctx_ok=(
                self.spw_ctx_ok.to(device, non_blocking=non_blocking)
                if self.spw_ctx_ok is not None
                else None
            ),
            spw_ctx_rank=(
                self.spw_ctx_rank.to(device, non_blocking=non_blocking)
                if self.spw_ctx_rank is not None
                else None
            ),
            row=self.row,
            chunk_meta=self.chunk_meta,
            group_ids=self.group_ids,
        )


@dataclass
class _V2PixelIndex:
    """Cached integer layout for one group."""

    field: int
    chunks: list[_ChunkUnit]
    t_scan: np.ndarray  # (T_g,) float32
    parts: list[tuple[int, int, _ChunkUnit, np.ndarray, np.ndarray, np.ndarray]]
    ant_slot: np.ndarray  # (NB_g, 2) int64
    times: np.ndarray  # (T_g,) int64 millisecond keys
    ukey: np.ndarray  # (NB_g,) int64 sorted baseline keys


class V2VisDataset:
    """Chunked pol-token visibility dataset over extracted native directories."""

    def __init__(
        self,
        native_dirs: str | Path | Sequence[str | Path],
        chunk_size: int = 128,
        time_window: int = 5,
        group_by_chunk: bool = True,
        spw_context: bool = True,
        amp_mode: str = "continuum_ratio",
        noise_rows: int = 20000,
        seed: int = 0,
    ) -> None:
        self.chunk_size = _validate_pos_int(chunk_size, "chunk_size")
        self.time_window = _validate_pos_int(time_window, "time_window")
        self.noise_rows = _validate_pos_int(noise_rows, "noise_rows")
        self.group_by_chunk = bool(group_by_chunk)
        self.spw_context = bool(spw_context)
        if amp_mode not in AMP_MODES:
            raise ValueError(f"unknown amp_mode {amp_mode!r}; expected one of {AMP_MODES}")
        self.amp_mode = amp_mode

        if isinstance(native_dirs, (str, Path)):
            dir_list = [Path(native_dirs)]
        else:
            dir_list = [Path(d) for d in native_dirs]
        if not dir_list:
            raise ValueError("native_dirs must be non-empty")

        rng = np.random.default_rng(seed)

        self.fields: list[_V2Field] = []
        cols: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "field",
                "spw",
                "local",
                "ant1",
                "ant2",
                "scan",
                "time",
                "t_scan",
                "el",
                "bl_len",
            )
        }
        self.has_meta = True
        self.has_bbc = True
        npols: set[int] = set()

        for fi, d in enumerate(dir_list):
            if not d.is_dir():
                raise FileNotFoundError(f"native directory not found: {d}")
            spws = sorted(int(p.stem.split("_")[0][3:]) for p in d.glob("spw*_meta.npz"))
            if not spws:
                raise FileNotFoundError(f"no spw*_meta.npz files found in {d}")

            V: dict[int, np.ndarray] = {}
            cw: dict[int, float] = {}
            nch: dict[int, int] = {}
            cf: dict[int, np.ndarray] = {}
            bbc: dict[int, int] = {}

            for s in spws:
                vis_path = d / f"spw{s}_vis.npy"
                meta_path = d / f"spw{s}_meta.npz"
                V[s] = np.load(vis_path, mmap_mode="r")
                if V[s].ndim != 3:
                    raise ValueError(
                        f"{vis_path}: expected 3D (nrow, npol, nchan), got {V[s].shape}"
                    )
                with np.load(meta_path) as meta:
                    f = np.asarray(meta["chan_freq"], dtype=np.float64).ravel()
                    nchan_s = int(V[s].shape[2])
                    if f.size != nchan_s:
                        raise ValueError(
                            f"{meta_path}: chan_freq length {f.size} != vis nchan {nchan_s}"
                        )
                    cw[s] = float(np.median(np.abs(np.diff(f)))) if f.size > 1 else 0.0
                    nch[s] = nchan_s
                    cf[s] = f
                    if "bbc" in meta.files:
                        bbc[s] = int(np.asarray(meta["bbc"]).item())
                    npols.add(int(V[s].shape[1]))

                    ant1 = np.asarray(meta["ant1"], dtype=np.int64)
                    ant2 = np.asarray(meta["ant2"], dtype=np.int64)
                    scan = np.asarray(meta["scan"], dtype=np.int64)
                    time = np.asarray(meta["time"], dtype=np.float64)
                    uvw = np.asarray(meta["uvw"], dtype=np.float64)
                    n = len(ant1)
                    if n != int(V[s].shape[0]):
                        raise ValueError(
                            f"{meta_path}: metadata rows {n} != vis rows {V[s].shape[0]}"
                        )

                    cols["field"].append(np.full(n, fi, dtype=np.int64))
                    cols["spw"].append(np.full(n, s, dtype=np.int64))
                    cols["local"].append(np.arange(n, dtype=np.int64))
                    cols["ant1"].append(ant1)
                    cols["ant2"].append(ant2)
                    cols["scan"].append(scan)
                    cols["time"].append(time)
                    if "t_scan" in meta.files and "el" in meta.files:
                        cols["t_scan"].append(np.asarray(meta["t_scan"], dtype=np.float32))
                        cols["el"].append(np.asarray(meta["el"], dtype=np.float32))
                    else:
                        self.has_meta = False
                        cols["t_scan"].append(np.zeros(n, dtype=np.float32))
                        cols["el"].append(np.zeros((n, 2), dtype=np.float32))
                    cols["bl_len"].append(
                        np.linalg.norm(uvw, axis=1).astype(np.float32)
                        if n > 0
                        else np.zeros(0, dtype=np.float32)
                    )

            per = max(1, self.noise_rows // len(spws))
            chunk_samp: list[np.ndarray] = []
            for s in spws:
                nrows_s = len(V[s])
                if nrows_s == 0:
                    continue
                take_n = min(per, nrows_s)
                rows = np.sort(rng.choice(nrows_s, size=take_n, replace=False))
                arr = np.asarray(V[s][rows])
                for sl in chunk_spw_slices(nch[s], chunk_size=self.chunk_size):
                    chunk_samp.append(arr[:, :, sl])
            sigma = robust_noise(chunk_samp)
            ref = continuum_ref(chunk_samp)

            bb_frac_map: dict[int, np.ndarray] | None = None
            if len(bbc) == len(spws):
                bb_frac_map = {}
                for s in spws:
                    fs = np.concatenate([cf[q] for q in spws if bbc[q] == bbc[s]])
                    fmin = float(np.min(fs))
                    span = float(np.max(fs) - fmin)
                    if span > 0.0:
                        bb_frac_map[s] = np.clip((cf[s] - fmin) / span, 0.0, 1.0).astype(
                            np.float32
                        )
                    else:
                        bb_frac_map[s] = np.zeros(nch[s], dtype=np.float32)
            else:
                self.has_bbc = False

            raw_units: list[tuple[float, int, int, int, int, np.ndarray]] = []
            for s in spws:
                slices = chunk_spw_slices(nch[s], chunk_size=self.chunk_size)
                for ci, sl in enumerate(slices):
                    c0, c1 = int(sl.start), int(sl.stop)
                    cen = float(np.mean(cf[s][c0:c1]))
                    bbf = (
                        bb_frac_map[s][c0:c1].copy()
                        if bb_frac_map is not None
                        else np.zeros(c1 - c0, dtype=np.float32)
                    )
                    raw_units.append((cen, s, ci, c0, c1, bbf))

            raw_units.sort(key=lambda item: (item[0], item[1], item[2]))
            chunks_ranked: list[_ChunkUnit] = []
            spw_chunks: dict[int, list[_ChunkUnit]] = {s: [] for s in spws}
            for rank_idx, (cen, s, ci, c0, c1, bbf) in enumerate(raw_units):
                unit = _ChunkUnit(
                    spw=s,
                    chunk_idx=ci,
                    c_start=c0,
                    c_stop=c1,
                    nchan=c1 - c0,
                    rank=rank_idx,
                    center_freq=cen,
                    bb_frac=bbf,
                )
                chunks_ranked.append(unit)
                spw_chunks[s].append(unit)
            for s in spws:
                spw_chunks[s].sort(key=lambda u: u.chunk_idx)

            self.fields.append(
                _V2Field(
                    name=d.name,
                    V=V,
                    sigma=sigma,
                    ref=ref,
                    chan_width=cw,
                    nchan=nch,
                    chunks=chunks_ranked,
                    spw_chunks=spw_chunks,
                    bb_frac=bb_frac_map,
                )
            )

        if len(npols) != 1:
            raise ValueError(f"fields/SPWs differ in number of polarisations: {sorted(npols)}")
        self.npol = npols.pop()

        c = {k: np.concatenate(v) for k, v in cols.items()}
        self.row_field = c["field"].astype(np.int64, copy=False)
        self.row_spw = c["spw"].astype(np.int64, copy=False)
        self.row_local = c["local"].astype(np.int64, copy=False)
        self.ant1_all = c["ant1"].astype(np.int64, copy=False)
        self.ant2_all = c["ant2"].astype(np.int64, copy=False)
        self.scan_all = c["scan"].astype(np.int64, copy=False)
        self.t_scan_all = c["t_scan"].astype(np.float32, copy=False)
        self.el_all = c["el"].astype(np.float32, copy=False)
        self.bl_len_all = c["bl_len"].astype(np.float32, copy=False)
        self.n = int(len(self.row_spw))

        tkey = np.round(c["time"] * 1000.0).astype(np.int64)
        self.tkey_all = tkey

        self.group_rows: list[np.ndarray] = []
        self.group_chunks: list[list[_ChunkUnit]] = []
        self.group_keys: np.ndarray = np.empty(
            (0, 4 if self.group_by_chunk else 3), dtype=np.int64
        )

        if self.n > 0:
            inst = np.stack([self.row_field, self.scan_all, tkey], axis=1)
            u_inst, iinv = np.unique(inst, axis=0, return_inverse=True)
            iinv = iinv.reshape(-1)
            _, first_idx, fs_inv = np.unique(
                u_inst[:, :2], axis=0, return_index=True, return_inverse=True
            )
            idx_in_scan = np.arange(len(u_inst), dtype=np.int64) - first_idx[fs_inv.reshape(-1)]
            window = idx_in_scan[iinv] // self.time_window
            tw_col = window if self.time_window > 1 else tkey

            if self.group_by_chunk:
                base_keys = np.stack([self.row_field, self.scan_all, tw_col, self.row_spw], axis=1)
            else:
                base_keys = np.stack([self.row_field, self.scan_all, tw_col], axis=1)

            uniq_keys, ginv = np.unique(base_keys, axis=0, return_inverse=True)
            ginv = ginv.reshape(-1)
            order = np.argsort(ginv, kind="stable")
            bounds = np.searchsorted(ginv[order], np.arange(len(uniq_keys) + 1))

            if self.group_by_chunk:
                entries: list[tuple[tuple[int, int, int, int], np.ndarray, list[_ChunkUnit]]] = []
                for gi in range(len(uniq_keys)):
                    rows_g = order[bounds[gi] : bounds[gi + 1]]
                    fi = int(uniq_keys[gi, 0])
                    sc = int(uniq_keys[gi, 1])
                    tw = int(uniq_keys[gi, 2])
                    spw = int(uniq_keys[gi, 3])
                    for unit in self.fields[fi].spw_chunks[spw]:
                        entries.append(((fi, sc, tw, unit.rank), rows_g, [unit]))
                entries.sort(key=lambda item: item[0])
                self.group_keys = np.array([e[0] for e in entries], dtype=np.int64)
                self.group_rows = [e[1] for e in entries]
                self.group_chunks = [e[2] for e in entries]
            else:
                self.group_keys = uniq_keys.astype(np.int64, copy=False)
                for gi in range(len(uniq_keys)):
                    rows_g = order[bounds[gi] : bounds[gi + 1]]
                    fi = int(uniq_keys[gi, 0])
                    present_spws = set(int(s) for s in np.unique(self.row_spw[rows_g]))
                    chunks_g = [u for u in self.fields[fi].chunks if u.spw in present_spws]
                    self.group_rows.append(rows_g)
                    self.group_chunks.append(chunks_g)

        self._pi_lock = threading.Lock()
        self._pixel_index: dict[int, _V2PixelIndex] = {}
        self._ant_stride = (
            int(max(self.ant1_all.max(), self.ant2_all.max())) + 1 if self.n > 0 else 1
        )

        self._ctx_lock = threading.Lock()
        self._ctx_cap = max(2 * max(self.time_window, 1), len(self.fields), 8)
        self._ctx_cache: OrderedDict[
            tuple[int, int], list[tuple[int, np.ndarray, torch.Tensor, torch.Tensor]]
        ] = OrderedDict()
        self._ctx_index: dict[tuple[int, int], list[tuple[int, np.ndarray, np.ndarray]]] = {}
        if self.spw_context and self.n > 0:
            o_ctx = np.lexsort((self.row_local, self.row_spw, self.tkey_all, self.row_field))
            rf = self.row_field[o_ctx]
            rt = self.tkey_all[o_ctx]
            rs = self.row_spw[o_ctx]
            cuts = np.flatnonzero(
                np.r_[True, (rf[1:] != rf[:-1]) | (rt[1:] != rt[:-1]) | (rs[1:] != rs[:-1]), True]
            )
            pkeys = self.ant1_all[o_ctx] * self._ant_stride + self.ant2_all[o_ctx]
            locs = self.row_local[o_ctx]
            for a, b_idx in zip(cuts[:-1], cuts[1:]):
                key_ft = (int(rf[a]), int(rt[a]))
                self._ctx_index.setdefault(key_ft, []).append(
                    (int(rs[a]), locs[a:b_idx], pkeys[a:b_idx])
                )

    def _spw_ctx_for_instant(
        self, fi: int, tk: int
    ) -> list[tuple[int, np.ndarray, torch.Tensor, torch.Tensor]]:
        key_ft = (fi, tk)
        with self._ctx_lock:
            cached = self._ctx_cache.get(key_ft)
            if cached is not None:
                self._ctx_cache.move_to_end(key_ft)
                return cached

        fld = self.fields[fi]
        entries: list[tuple[int, np.ndarray, torch.Tensor, torch.Tensor]] = []
        for spw, loc, pkey in self._ctx_index.get(key_ft, ()):
            buf = torch.empty((len(loc),) + fld.V[spw].shape[1:], dtype=torch.complex64)
            _take_complex64(fld.V[spw], loc, buf)
            for unit in fld.spw_chunks[spw]:
                v_chunk = buf[:, :, unit.c_start : unit.c_stop]
                feat = encode_pol_tokens(
                    v_chunk, fld.sigma, mode=self.amp_mode, ref=fld.ref
                )
                nz = ((v_chunk.real != 0) | (v_chunk.imag != 0)) & (v_chunk.abs() > 0)
                ctx_ok = nz.any(dim=-1)
                feat_nan = feat.masked_fill(~nz[..., None], float("nan"))
                med = torch.nan_to_num(
                    torch.nanmedian(feat_nan, dim=-2).values, nan=0.0
                ).float()
                entries.append((unit.rank, pkey, med, ctx_ok))

        with self._ctx_lock:
            self._ctx_cache[key_ft] = entries
            self._ctx_cache.move_to_end(key_ft)
            while len(self._ctx_cache) > self._ctx_cap:
                self._ctx_cache.popitem(last=False)
        return entries

    @property
    def n_groups(self) -> int:
        return len(self.group_rows)

    def group_sizes(self) -> np.ndarray:
        return np.array([len(g) for g in self.group_rows], dtype=np.int64)

    def group_field(self, g: int) -> int:
        return int(self.group_keys[g, 0])

    def middle_groups(self) -> list[int]:
        """Deterministic middle-of-scan groups."""
        if self.n_groups == 0:
            return []
        k = self.group_keys
        rest = np.delete(k, 2, axis=1)
        out: list[int] = []
        for u in np.unique(rest, axis=0):
            g = np.flatnonzero((rest == u).all(axis=1))
            g = g[np.argsort(k[g, 2], kind="stable")]
            out.append(int(g[len(g) // 2]))
        return sorted(out)


def v2_pixel_index(ds: V2VisDataset, g: int) -> _V2PixelIndex:
    """Compute and cache the integer layout of group ``g``."""
    with ds._pi_lock:
        cached = ds._pixel_index.get(g)
        if cached is not None:
            return cached

    r = ds.group_rows[g]
    fi = ds.group_field(g)
    chunks = ds.group_chunks[g]

    pairs = np.stack([ds.ant1_all[r], ds.ant2_all[r]], axis=1)
    upairs, bl_of_row = np.unique(pairs, axis=0, return_inverse=True)
    bl_of_row = bl_of_row.reshape(-1)
    _, inv = np.unique(upairs, return_inverse=True)
    ant_slot = inv.reshape(-1, 2).astype(np.int64, copy=False)

    times, ti_of_row = np.unique(ds.tkey_all[r], return_inverse=True)
    ti_of_row = ti_of_row.reshape(-1)
    t_scan = np.array(
        [ds.t_scan_all[r][ti_of_row == ti][0] for ti in range(len(times))],
        dtype=np.float32,
    )

    parts: list[tuple[int, int, _ChunkUnit, np.ndarray, np.ndarray, np.ndarray]] = []
    r_spw = ds.row_spw[r]
    r_loc = ds.row_local[r]
    for ti in range(len(times)):
        t_mask = ti_of_row == ti
        for si, unit in enumerate(chunks):
            sel = np.flatnonzero((r_spw == unit.spw) & t_mask)
            if not len(sel):
                continue
            o = np.argsort(r_loc[sel])
            parts.append((ti, si, unit, r_loc[sel][o], bl_of_row[sel][o], r[sel][o]))

    ukey = (upairs[:, 0] * ds._ant_stride + upairs[:, 1]).astype(np.int64, copy=False)
    pi = _V2PixelIndex(
        field=fi,
        chunks=chunks,
        t_scan=t_scan,
        parts=parts,
        ant_slot=ant_slot,
        times=times,
        ukey=ukey,
    )
    with ds._pi_lock:
        ds._pixel_index[g] = pi
    return pi


def pack_matching_groups(
    ds: V2VisDataset,
    group_ids: Sequence[int] | None = None,
    *,
    max_batch_groups: int = 8,
    max_batch_tokens: int = 2_000_000,
) -> list[list[int]]:
    """Pack groups with identical ``(T, S, NB, C)`` shapes into ``B > 1`` batches.

    Preserves zero-padding efficiency (only groups with exact matching shapes
    are packed together) while keeping each batch within ``max_batch_groups``
    and ``max_batch_tokens``.
    """
    if max_batch_groups < 1:
        raise ValueError(f"max_batch_groups must be >= 1, got {max_batch_groups}")
    if max_batch_tokens < 1:
        raise ValueError(f"max_batch_tokens must be >= 1, got {max_batch_tokens}")

    gids = list(range(ds.n_groups)) if group_ids is None else [int(g) for g in group_ids]
    if not gids:
        return []

    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for g in gids:
        pi = v2_pixel_index(ds, g)
        t_len = len(pi.t_scan)
        s_len = len(pi.chunks)
        nb_len = len(pi.ant_slot)
        c_len = max((u.nchan for u in pi.chunks), default=0)
        key = (t_len, s_len, nb_len, c_len)
        buckets.setdefault(key, []).append(g)

    batches: list[list[int]] = []
    for (t_len, s_len, nb_len, c_len), bucket_gids in buckets.items():
        tok_per_group = max(1, t_len * s_len * nb_len * ds.npol * c_len)
        cap = min(max_batch_groups, max(1, max_batch_tokens // tok_per_group))
        for i in range(0, len(bucket_gids), cap):
            batches.append(bucket_gids[i : i + cap])
    return batches


def read_v2_pixels(
    ds: V2VisDataset,
    group_ids: Sequence[int],
    pin: bool = False,
) -> tuple[
    list[int],
    list[
        tuple[
            _V2PixelIndex,
            list[torch.Tensor],
            list[list[tuple[int, np.ndarray, torch.Tensor, torch.Tensor]]] | None,
        ]
    ],
]:
    """Disk/CPU prefetch stage: reads only the required chunk channel slices."""
    gids = [int(g) for g in group_ids]
    if not gids:
        raise ValueError("group_ids must be non-empty")
    out = []
    for g in gids:
        pi = v2_pixel_index(ds, g)
        src = ds.fields[pi.field].V
        Vs: list[torch.Tensor] = []
        for _, _, unit, loc, _, _ in pi.parts:
            src_chunk = src[unit.spw][:, :, unit.c_start : unit.c_stop]
            buf = torch.empty(
                (len(loc), ds.npol, unit.nchan),
                dtype=torch.complex64,
                pin_memory=pin,
            )
            _take_complex64(src_chunk, loc, buf)
            Vs.append(buf)
        ctxs = (
            [ds._spw_ctx_for_instant(pi.field, int(tk)) for tk in pi.times]
            if ds.spw_context
            else None
        )
        out.append((pi, Vs, ctxs))
    return gids, out


def build_v2_pixels(
    ds: V2VisDataset,
    read: tuple[
        list[int],
        list[
            tuple[
                _V2PixelIndex,
                list[torch.Tensor],
                list[list[tuple[int, np.ndarray, torch.Tensor, torch.Tensor]]] | None,
            ]
        ],
    ],
    device: str | torch.device = "cpu",
) -> V2PixelBatch:
    """Assemble and encode a :class:`V2PixelBatch` on ``device``."""
    group_ids, per = read
    P = ds.npol
    B = len(per)
    T = max(len(pi.t_scan) for pi, _, _ in per)
    S = max(len(pi.chunks) for pi, _, _ in per)
    NB = max(len(pi.ant_slot) for pi, _, _ in per)
    C = max(u.nchan for pi, _, _ in per for u in pi.chunks)

    x = torch.zeros(B, T, S, NB, P, C, 3, dtype=torch.float32, device=device)
    ok = torch.zeros(B, T, S, NB, P, C, dtype=torch.bool, device=device)
    ant_slot = torch.zeros(B, NB, 2, dtype=torch.int64)
    bl_ok = torch.zeros(B, NB, dtype=torch.bool)
    rank = torch.full((B, S), -1, dtype=torch.int64)
    t_scan = torch.zeros(B, T, dtype=torch.float32)
    bl_len = torch.zeros(B, T, NB, dtype=torch.float32)
    el = torch.zeros(B, T, NB, 2, dtype=torch.float32)
    nchan = torch.zeros(B, S, dtype=torch.int64)
    bb_frac = torch.zeros(B, S, C, dtype=torch.float32)
    row = np.full((B, T, S, NB), -1, dtype=np.int64)
    chunk_meta: list[list[tuple[int, int, int]]] = []

    spw_ctx = spw_ctx_ok = spw_ctx_rank = None
    if ds.spw_context:
        S_all = max(len(ds.fields[pi.field].chunks) for pi, _, _ in per)
        spw_ctx = torch.zeros(B, T, S_all, NB, P, 3, dtype=torch.float32)
        spw_ctx_ok = torch.zeros(B, T, S_all, NB, P, dtype=torch.bool)
        spw_ctx_rank = torch.full((B, S_all), -1, dtype=torch.int64)

    for b, (pi, Vs, ctxs) in enumerate(per):
        fld = ds.fields[pi.field]
        nb_b = len(pi.ant_slot)
        ant_slot[b, :nb_b] = torch.from_numpy(pi.ant_slot)
        bl_ok[b, :nb_b] = True
        t_scan[b, : len(pi.t_scan)] = torch.from_numpy(pi.t_scan)

        meta_b: list[tuple[int, int, int]] = []
        for si, unit in enumerate(pi.chunks):
            rank[b, si] = unit.rank
            nchan[b, si] = unit.nchan
            bb_frac[b, si, : unit.nchan] = torch.from_numpy(unit.bb_frac)
            meta_b.append((unit.spw, unit.c_start, unit.c_stop))
        while len(meta_b) < S:
            meta_b.append((-1, 0, 0))
        chunk_meta.append(meta_b)

        for (ti, si, unit, _, bl, rs), V in zip(pi.parts, Vs):
            c = unit.nchan
            blt = torch.from_numpy(bl).to(device, non_blocking=True)
            Vd = V.to(device, non_blocking=True)
            x[b, ti, si, blt, :, :c] = encode_pol_tokens(
                Vd, fld.sigma, mode=ds.amp_mode, ref=fld.ref
            )
            ok[b, ti, si, blt, :, :c] = True
            row[b, ti, si, bl] = rs
            bl_len[b, ti, bl] = torch.from_numpy(ds.bl_len_all[rs])
            el[b, ti, bl] = torch.from_numpy(ds.el_all[rs])

        if ds.spw_context and ctxs is not None and len(pi.ukey) > 0:
            assert spw_ctx is not None and spw_ctx_ok is not None and spw_ctx_rank is not None
            n_chunks_f = len(fld.chunks)
            spw_ctx_rank[b, :n_chunks_f] = torch.arange(n_chunks_f, dtype=torch.int64)
            ukey = pi.ukey
            for ti, entries in enumerate(ctxs):
                for si_all, pkey, med, ctx_ok in entries:
                    idx = np.searchsorted(ukey, pkey)
                    idx_c = np.minimum(idx, len(ukey) - 1)
                    m = (idx < len(ukey)) & (ukey[idx_c] == pkey)
                    if not m.any():
                        continue
                    bls = torch.from_numpy(idx[m])
                    mr = torch.from_numpy(m)
                    spw_ctx[b, ti, si_all, bls] = med[mr]
                    spw_ctx_ok[b, ti, si_all, bls] = ctx_ok[mr]

    return V2PixelBatch(
        x=x,
        ok=ok,
        ant_slot=ant_slot.to(device),
        bl_ok=bl_ok.to(device),
        rank=rank.to(device),
        t_scan=t_scan.to(device),
        bl_len=bl_len.to(device),
        el=el.to(device),
        nchan=nchan.to(device),
        bb_frac=bb_frac.to(device),
        spw_ctx=spw_ctx.to(device) if spw_ctx is not None else None,
        spw_ctx_ok=spw_ctx_ok.to(device) if spw_ctx_ok is not None else None,
        spw_ctx_rank=spw_ctx_rank.to(device) if spw_ctx_rank is not None else None,
        row=row,
        chunk_meta=chunk_meta,
        group_ids=group_ids,
    )


def collate_v2_pixels(
    ds: V2VisDataset,
    group_ids: Sequence[int],
    device: str | torch.device = "cpu",
) -> V2PixelBatch:
    """Collate ``group_ids`` into a dense :class:`V2PixelBatch` on ``device``."""
    return build_v2_pixels(ds, read_v2_pixels(ds, group_ids, pin=False), device=device)


def v2_pixel_batches(
    ds: V2VisDataset,
    group_batches: Iterable[Sequence[int]],
    device: str | torch.device = "cpu",
) -> Iterator[V2PixelBatch]:
    """Iterate :class:`V2PixelBatch` over ``group_batches`` with background prefetch."""
    pin = torch.device(device).type == "cuda"
    with ThreadPoolExecutor(max_workers=1) as ex:
        it = iter(group_batches)
        nxt = next(it, None)
        fut = ex.submit(read_v2_pixels, ds, nxt, pin) if nxt is not None else None
        while fut is not None:
            read = fut.result()
            nxt = next(it, None)
            fut = ex.submit(read_v2_pixels, ds, nxt, pin) if nxt is not None else None
            yield build_v2_pixels(ds, read, device=device)


__all__ = [
    "GroupBatchSampler",
    "V2PixelBatch",
    "V2VisDataset",
    "build_v2_pixels",
    "collate_v2_pixels",
    "pack_matching_groups",
    "read_v2_pixels",
    "v2_pixel_batches",
    "v2_pixel_index",
]
