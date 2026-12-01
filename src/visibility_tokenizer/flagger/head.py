"""Per-field 1-antenna 18D latent flagger head and fast batched streaming predictor.

Fixes all v2 head defects:
- Computes ``h_ctr`` strictly from ``one & effective_good`` (never ``cos(dphi) > 0.9``
  in thermal-noise target mode) and persists ``h_ctr`` inside ``head.pt`` so
  inference loads it verbatim with zero dependency on ``sample_latent.npz``.
- Uses 10% contiguous-time validation holdout, saves best-``val_macro_f1``
  checkpoint to ``head.pt``, seeds CUDA via ``torch.cuda.manual_seed_all(seed)``,
  guards against empty antennas, and persists ``bad_ant_pols`` from the
  per-antenna fault post-check.
- Optimizes ``write_head_masks`` with shape-matched ``B > 1`` group batching,
  vectorized scatter (eliminating the triple Python loop), and live-pixel
  ``chan_extend_frac`` (excluding exact-zero and dead-antenna rows).

100% CASA-free and AOFlagger-free.
"""

from __future__ import annotations

import json
import time
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..contracts import (
    DEFAULT_CHAN_EXTEND_FRAC,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_PHASE_COS_FLOOR,
    DEFAULT_SEED,
    FlagAccounting,
    FlaggerConfig,
    MaskSet,
    RegimeDecision,
)
from ..encoder.dataset import V2VisDataset, pack_matching_groups, v2_pixel_batches
from ..encoder.model import V2PixelTransformer
from .cluster import as_clusterer, as_sample
from .regime import compute_delay_centered_cos, detect_bad_ant_pols, detect_regime

HEAD_FORMAT: str = "visibility-tokenizer-v3-head"
LEGACY_HEAD_FORMAT: str = "visibility-tokenizer-v2-head"


@dataclass
class V2HeadConfig:
    in_dim: int = 18
    h_dim: int = 16
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    use_x: bool = False
    use_phase: bool = True
    n_classes: int = 2
    dropout: float = 0.0
    center_good: bool = True


class V2LabelHead(nn.Module):
    """Linear probe (``hidden_dim == 0``) or 1-hidden-layer MLP on frozen latents.

    Persists input normalization (``in_mean``, ``in_std``) and per-field good
    latent center (``h_ctr``) directly as model buffers.
    """

    def __init__(self, cfg: V2HeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("in_mean", torch.zeros(cfg.in_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(cfg.in_dim, dtype=torch.float32))
        self.register_buffer("h_ctr", torch.zeros(cfg.h_dim, dtype=torch.float32))
        self.bad_ant_pols: list[tuple[int, int]] = []
        if cfg.hidden_dim > 0:
            layers: list[nn.Module] = [
                nn.Linear(cfg.in_dim, cfg.hidden_dim),
                nn.GELU(),
            ]
            if cfg.dropout > 0.0:
                layers.append(nn.Dropout(cfg.dropout))
            layers.append(nn.Linear(cfg.hidden_dim, cfg.n_classes))
            self.net: nn.Module = nn.Sequential(*layers)
        else:
            self.net = nn.Linear(cfg.in_dim, cfg.n_classes)

    def set_norm(
        self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor
    ) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.in_mean.device)
        s = torch.as_tensor(std, dtype=torch.float32, device=self.in_std.device).clamp_min(1e-6)
        self.in_mean.copy_(m)
        self.in_std.copy_(s)

    def set_h_ctr(self, h_ctr: np.ndarray | torch.Tensor) -> None:
        c = torch.as_tensor(h_ctr, dtype=torch.float32, device=self.h_ctr.device)
        self.h_ctr.copy_(c)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        z = (feat - self.in_mean) / self.in_std
        return self.net(z)


def build_head_features(
    h: np.ndarray,
    x: np.ndarray,
    *,
    use_x: bool = False,
    use_phase: bool = True,
) -> np.ndarray:
    """Assemble ``[h, x]`` (19D), ``[h, cos, sin]`` (18D), or ``h`` (16D) float32 array."""
    h32 = np.asarray(h, dtype=np.float32)
    if use_x:
        x32 = np.asarray(x, dtype=np.float32)
        return np.concatenate([h32, x32], axis=-1)
    if use_phase:
        x32 = np.asarray(x, dtype=np.float32)
        return np.concatenate([h32, x32[..., 1:3]], axis=-1)
    return h32


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 2) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
    return float(np.mean(f1s)) if f1s else 0.0


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _contiguous_time_val_mask(t: np.ndarray, val_frac: float) -> np.ndarray:
    """Hold out the final ``val_frac`` of unique timestamps (no temporal leak)."""
    n = len(t)
    if n < 2 or val_frac <= 0.0:
        return np.zeros(n, dtype=bool)
    ut = np.unique(t)
    if len(ut) >= 5:
        cut_idx = max(1, int(round((1.0 - val_frac) * len(ut))))
        cut_t = ut[min(cut_idx, len(ut) - 1)]
        is_val = t >= cut_t
        if is_val.any() and not is_val.all():
            return is_val
    n_val = max(1, min(n - 1, int(round(n * val_frac))))
    is_val = np.zeros(n, dtype=bool)
    is_val[-n_val:] = True
    return is_val


def train_perfield_1ant_head(
    sample: Mapping[str, Any] | str | Path,
    clusterer: Mapping[str, Any] | str | Path,
    out_dir: str | Path,
    *,
    config: FlaggerConfig | None = None,
    regime: RegimeDecision | None = None,
    phase_cos_floor: float | None = None,
    hidden_dim: int | None = None,
    epochs: int = 40,
    batch_size: int = 2048,
    lr: float = 2e-3,
    val_frac: float = 0.10,
    seed: int | None = None,
    device: str | torch.device = "cpu",
    ant_names: list[str] | tuple[str, ...] | None = None,
) -> tuple[V2LabelHead, dict[str, Any], RegimeDecision]:
    """Train a 2-class 18D ``[h - h_ctr, cos(dphi), sin(dphi)]`` head on 1
    healthy reference antenna with 10% contiguous-time holdout and
    best-``val_macro_f1`` checkpointing into ``out_dir / 'head.pt'``."""
    cfg_f = FlaggerConfig() if config is None else config
    eff_phase_floor = (
        float(phase_cos_floor) if phase_cos_floor is not None else float(cfg_f.phase_cos_floor)
    )
    eff_hidden_dim = int(hidden_dim) if hidden_dim is not None else int(cfg_f.hidden_dim)
    eff_seed = int(seed) if seed is not None else int(cfg_f.seed)
    eff_scope = str(cfg_f.head_scope)
    t_start = time.perf_counter()

    torch.manual_seed(eff_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eff_seed)
    rng = np.random.default_rng(eff_seed)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    s = as_sample(sample)
    cl = as_clusterer(clusterer)

    h = np.asarray(s["h"], dtype=np.float32)
    x = np.asarray(s["x"], dtype=np.float32)
    a1 = np.asarray(s["ant1"], dtype=np.int64)
    a2 = np.asarray(s["ant2"], dtype=np.int64)
    spw = np.asarray(s["spw"], dtype=np.int64)
    pol = np.asarray(s["pol"], dtype=np.int64)
    t_arr = (
        np.asarray(s["time"], dtype=np.float64)
        if "time" in s
        else np.arange(len(h), dtype=np.float64)
    )
    lab = np.asarray(cl["lab_sample"], dtype=np.int64)

    nz = x[:, 0] > 0.0
    if not nz.any():
        raise ValueError("sample has zero nonzero pixels; cannot train per-field head")

    reg = (
        detect_regime(
            s,
            cl,
            phase_cos_floor=eff_phase_floor,
            ant_names=ant_names,
        )
        if regime is None
        else regime
    )
    if reg.ref_ant is None:
        raise ValueError("RegimeDecision.ref_ant must not be None")

    bad_ant_pols = detect_bad_ant_pols(s, cl, reg)

    one = ((a1 == reg.ref_ant) | (a2 == reg.ref_ant)) & nz
    if not one.any():
        raise ValueError(f"selected ref_ant={reg.ref_ant} has zero nonzero pixels")

    eff_good_arr = np.asarray(list(reg.effective_good_ids), dtype=np.int64)
    is_eff_good_all = np.isin(lab, eff_good_arr)

    # Strictly compute h_ctr from one & effective_good (never cos(dphi) > 0.9 in target mode).
    one_good = one & is_eff_good_all
    if one_good.any():
        h_ctr = np.median(h[one_good], axis=0).astype(np.float32)
    else:
        h_ctr = np.median(h[one], axis=0).astype(np.float32)

    # Training pixels: the reference antenna's share of the sample ("ref_ant"),
    # or every labelled nonzero sample pixel ("all"). h_ctr stays ref-antenna-only.
    train_px = nz if eff_scope == "all" else one

    if reg.coherent_sky:
        centered_cos, _, _ = compute_delay_centered_cos(
            x,
            a1,
            a2,
            spw,
            pol,
            ref_mask=is_eff_good_all & nz if (is_eff_good_all & nz).any() else nz,
            min_group_pixels=2,
        )
        y_all = (
            (~is_eff_good_all[train_px]) | (centered_cos[train_px] < eff_phase_floor)
        ).astype(np.int64)
    else:
        y_all = (~is_eff_good_all[train_px]).astype(np.int64)

    feat_all = build_head_features(
        h[train_px] - h_ctr, x[train_px], use_x=False, use_phase=True
    )

    val_antennas: list[int] = []
    if eff_scope == "all":
        # Hold out whole antennas (never the reference antenna): every baseline
        # touching a held-out antenna is validation, the rest is training.
        cand = np.unique(np.concatenate([a1[nz], a2[nz]]))
        cand = cand[cand != int(reg.ref_ant)]
        n_hold = max(1, int(round(val_frac * (len(cand) + 1))))
        n_hold = min(n_hold, max(len(cand) - 1, 1))
        val_antennas = sorted(int(a) for a in rng.choice(cand, size=n_hold, replace=False))
        is_val = np.isin(a1[train_px], val_antennas) | np.isin(a2[train_px], val_antennas)
    else:
        is_val = _contiguous_time_val_mask(t_arr[one], val_frac)
    if is_val.any() and (~is_val).any():
        X_tr, Y_tr = feat_all[~is_val], y_all[~is_val]
        X_va, Y_va = feat_all[is_val], y_all[is_val]
    else:
        X_tr, Y_tr = feat_all, y_all
        X_va, Y_va = feat_all, y_all

    h_dim = int(h.shape[1])
    head_cfg = V2HeadConfig(
        in_dim=int(feat_all.shape[1]),
        h_dim=h_dim,
        hidden_dim=eff_hidden_dim,
        use_x=False,
        use_phase=True,
        n_classes=2,
        center_good=True,
    )
    dev = torch.device(device)
    head = V2LabelHead(head_cfg).to(dev)
    head.set_norm(X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-6)
    head.set_h_ctr(h_ctr)
    head.bad_ant_pols = list(bad_ant_pols)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    X_tr_t = torch.from_numpy(X_tr).to(dev)
    Y_tr_t = torch.from_numpy(Y_tr).to(dev)
    X_va_t = torch.from_numpy(X_va).to(dev)
    Y_va_t = torch.from_numpy(Y_va).to(dev)

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_ep = -1
    history: list[dict[str, float]] = []
    n_tr = len(X_tr_t)
    head_path = out / "head.pt"

    for ep in range(int(epochs)):
        head.train()
        perm = torch.from_numpy(rng.permutation(n_tr)).to(dev)
        tot_loss = 0.0
        n_batches = 0
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            loss = F.cross_entropy(head(X_tr_t[idx]), Y_tr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += float(loss.detach().item())
            n_batches += 1

        head.eval()
        with torch.no_grad():
            va_logits = head(X_va_t)
            va_loss = float(F.cross_entropy(va_logits, Y_va_t).item())
            va_pred = va_logits.argmax(dim=-1).cpu().numpy()
        f1 = macro_f1(Y_va, va_pred, n_classes=2)
        tr_loss = tot_loss / max(n_batches, 1)
        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_macro_f1": f1,
            }
        )

        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and va_loss < best_val_loss):
            best_f1 = f1
            best_val_loss = va_loss
            best_ep = ep
            payload = {
                "format": HEAD_FORMAT,
                "head_cfg": asdict(head_cfg),
                "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "h_ctr": h_ctr.tolist(),
                "bad_ant_pols": [[int(a), int(p)] for a, p in bad_ant_pols],
                "regime": reg.to_dict(),
                "ref_ant": int(reg.ref_ant),
                "best_epoch": int(best_ep),
                "best_val_macro_f1": float(best_f1),
                "best_val_loss": float(best_val_loss),
                "n_train": int(len(X_tr)),
                "n_val": int(len(X_va)),
                "train_bad_pct": float(Y_tr.mean() * 100.0),
                "val_bad_pct": float(Y_va.mean() * 100.0),
                "classes": ["good", "bad"],
            }
            _atomic_save(payload, head_path)

    ck = torch.load(head_path, map_location="cpu", weights_only=False)
    head.load_state_dict(ck["state_dict"], strict=True)
    head.to(dev).eval()

    summary: dict[str, Any] = {
        "ref_ant": int(reg.ref_ant),
        "ref_ant_name": reg.ref_ant_name,
        "coherent_sky": bool(reg.coherent_sky),
        "sky_resultant": float(reg.sky_resultant),
        "sky_med_cos": float(reg.sky_med_cos),
        "best_epoch": int(best_ep),
        "best_val_macro_f1": float(best_f1),
        "best_val_loss": float(best_val_loss),
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "train_bad_pct": float(Y_tr.mean() * 100.0),
        "val_bad_pct": float(Y_va.mean() * 100.0),
        "bad_ant_pols": [[int(a), int(p)] for a, p in bad_ant_pols],
        "head_cfg": asdict(head_cfg),
        "head_path": str(head_path),
        "head_scope": eff_scope,
        "val_scheme": "held_out_antennas" if eff_scope == "all" else "last_time_fraction",
        "val_antennas": val_antennas,
        "train_seconds": float(time.perf_counter() - t_start),
        "history": history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return head, summary, reg


def load_label_head(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> V2LabelHead:
    """Load a trained :class:`V2LabelHead` from ``head.pt`` (or directory) with
    ``h_ctr`` and ``bad_ant_pols`` restored verbatim."""
    p = Path(path)
    if p.is_dir():
        cand = p / "head.pt"
        p = cand if cand.exists() else (p / "best.pt")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    fmt = ck.get("format")
    if fmt not in (HEAD_FORMAT, LEGACY_HEAD_FORMAT):
        raise ValueError(f"unexpected head format in {p}: {fmt!r}")

    raw_cfg = dict(ck["head_cfg"])
    if "h_dim" not in raw_cfg:
        if "h_ctr" in ck:
            raw_cfg["h_dim"] = len(ck["h_ctr"])
        elif raw_cfg.get("use_x"):
            raw_cfg["h_dim"] = int(raw_cfg["in_dim"]) - 3
        elif raw_cfg.get("use_phase"):
            raw_cfg["h_dim"] = int(raw_cfg["in_dim"]) - 2
        else:
            raw_cfg["h_dim"] = int(raw_cfg["in_dim"])

    cfg = V2HeadConfig(**raw_cfg)
    head = V2LabelHead(cfg)
    sd = dict(ck["state_dict"])
    if "h_ctr" not in sd:
        if "h_ctr" in ck:
            sd["h_ctr"] = torch.as_tensor(ck["h_ctr"], dtype=torch.float32)
        else:
            sd["h_ctr"] = torch.zeros(cfg.h_dim, dtype=torch.float32)
    head.load_state_dict(sd, strict=True)
    head.bad_ant_pols = [
        (int(pair[0]), int(pair[1])) for pair in ck.get("bad_ant_pols", ())
    ]
    head.to(device).eval()
    return head


def predict_head_on_sample(
    head: V2LabelHead,
    sample: Mapping[str, Any] | str | Path,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 65536,
) -> tuple[np.ndarray, dict[str, float]]:
    """Predict class IDs on a sample using the head's persisted ``h_ctr``."""
    s = as_sample(sample)
    x = np.asarray(s["x"], dtype=np.float32)
    h = np.asarray(s["h"], dtype=np.float32)
    zero = x[:, 0] == 0.0
    zero_cls = int(head.cfg.n_classes)
    pred = np.full(len(x), zero_cls, dtype=np.int16)

    nz_idx = np.flatnonzero(~zero)
    if nz_idx.size > 0:
        h_nz = h[nz_idx]
        x_nz = x[nz_idx]
        if head.cfg.center_good:
            h_ctr_np = head.h_ctr.detach().cpu().numpy()
            h_nz = h_nz - h_ctr_np
        feat = build_head_features(
            h_nz, x_nz, use_x=head.cfg.use_x, use_phase=head.cfg.use_phase
        )
        dev = torch.device(device)
        head = head.to(dev).eval()
        out_cls = np.empty(nz_idx.size, dtype=np.int16)
        with torch.no_grad():
            for i in range(0, nz_idx.size, batch_size):
                ft = torch.from_numpy(feat[i : i + batch_size]).to(dev)
                out_cls[i : i + batch_size] = head(ft).argmax(dim=-1).cpu().numpy()
        pred[nz_idx] = out_cls

    n = max(len(pred), 1)
    stats = {
        "n_pixels": int(len(pred)),
        "good_pct": float((pred == 0).sum() / n * 100.0),
        "bad_pct": float(((pred > 0) & (pred < zero_cls)).sum() / n * 100.0),
        "zeros_pct": float((pred == zero_cls).sum() / n * 100.0),
        "flagged_pct": float((pred != 0).sum() / n * 100.0),
    }
    return pred, stats


def write_head_masks(
    model: V2PixelTransformer,
    head: V2LabelHead,
    native_dir: str | Path,
    out_mask_dir: str | Path,
    *,
    chunk_size: int = 64,
    time_window: int = 5,
    device: str | torch.device = "cpu",
    chan_extend_frac: float | None = DEFAULT_CHAN_EXTEND_FRAC,
    mask_label: str = "vistok",
    max_batch_groups: int = 8,
    max_batch_tokens: int = 2_000_000,
) -> MaskSet:
    """Single-pass batched GPU inference: native visibilities -> boolean
    ``spw{dd}_{mask_label}.npy`` masks + unified :class:`MaskSet` accounting.

    Uses ``head.h_ctr`` persisted inside ``head.pt`` (zero dependency on
    ``sample_latent.npz``), packs shape-matched groups into ``B > 1`` batches,
    uses vectorized scatter into per-SPW masks, applies ``head.bad_ant_pols``
    per-antenna fault post-check, and computes ``chan_extend_frac`` strictly
    over live (non-zero, non-dead-antenna) pixels.
    """
    if chan_extend_frac is not None and not (0.0 < float(chan_extend_frac) <= 1.0):
        raise ValueError(
            f"chan_extend_frac must be in (0, 1] or None, got {chan_extend_frac}"
        )

    ndir = Path(native_dir)
    mdir = Path(out_mask_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    model = model.to(dev).eval()
    head = head.to(dev).eval()

    h_center_t: torch.Tensor | None = head.h_ctr.to(dev) if head.cfg.center_good else None

    ds = V2VisDataset(
        [ndir],
        chunk_size=chunk_size,
        time_window=time_window,
        group_by_chunk=True,
        spw_context=model.cfg.spw_context,
        amp_mode=model.cfg.amp_mode,
        seed=0,
    )
    field = ds.fields[0]
    masks: dict[int, np.ndarray] = {}
    is_zero_masks: dict[int, np.ndarray] = {}
    for spw_id in sorted(field.V):
        shape = (int(len(field.V[spw_id])), int(ds.npol), int(field.nchan[spw_id]))
        masks[int(spw_id)] = np.zeros(shape, dtype=bool)
        is_zero_masks[int(spw_id)] = np.zeros(shape, dtype=bool)

    group_batches = pack_matching_groups(
        ds, max_batch_groups=max_batch_groups, max_batch_tokens=max_batch_tokens
    )
    with torch.no_grad():
        for batch in v2_pixel_batches(ds, group_batches, device=dev):
            mask_zero = torch.zeros_like(batch.ok)
            _, _, h = model.forward_batch(batch, mask_zero, mask_style=None)
            ok = batch.ok
            h_use = h - h_center_t if h_center_t is not None else h
            if head.cfg.use_x:
                feat = torch.cat([h_use, batch.x], dim=-1)
            elif head.cfg.use_phase:
                feat = torch.cat([h_use, batch.x[..., 1:3]], dim=-1)
            else:
                feat = h_use

            flat_ok = ok.reshape(-1)
            flat_feat = feat.reshape(-1, feat.shape[-1])[flat_ok]
            zero_grid_t = (batch.x[..., 0] == 0.0) & ok
            flat_zero = zero_grid_t.reshape(-1)[flat_ok]
            pred_nz = head(flat_feat).argmax(dim=-1)
            is_flag_flat = (pred_nz != 0) | flat_zero

            flag_grid = torch.zeros_like(ok)
            flag_grid.reshape(-1)[flat_ok] = is_flag_flat

            flag_np = (flag_grid & ok).cpu().numpy()
            zero_np = zero_grid_t.cpu().numpy()
            row_np = np.asarray(batch.row)

            # Vectorized scatter grouped by (spw_id, c0, c1) across (B, T, S, NB).
            B, _, S = row_np.shape[:3]
            by_slice: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
            for b in range(B):
                for s_idx in range(S):
                    spw_id, c0, c1 = batch.chunk_meta[b][s_idx]
                    if spw_id >= 0:
                        by_slice.setdefault((int(spw_id), int(c0), int(c1)), []).append(
                            (b, s_idx)
                        )

            for (spw_id, c0, c1), bs_pairs in by_slice.items():
                width = c1 - c0
                dst = masks[spw_id]
                z_dst = is_zero_masks[spw_id]
                r_parts: list[np.ndarray] = []
                f_parts: list[np.ndarray] = []
                z_parts: list[np.ndarray] = []
                for b, s_idx in bs_pairs:
                    rows_bs = row_np[b, :, s_idx, :]  # (T, NB)
                    ti_idx, nb_idx = np.nonzero(rows_bs >= 0)
                    if not len(ti_idx):
                        continue
                    r_parts.append(ds.row_local[rows_bs[ti_idx, nb_idx]])
                    f_parts.append(flag_np[b, ti_idx, s_idx, nb_idx, :, :width])
                    z_parts.append(zero_np[b, ti_idx, s_idx, nb_idx, :, :width])
                if not r_parts:
                    continue
                if len(r_parts) == 1:
                    r_loc = r_parts[0]
                    f_blk = f_parts[0]
                    z_blk = z_parts[0]
                else:
                    r_loc = np.concatenate(r_parts, axis=0)
                    f_blk = np.concatenate(f_parts, axis=0)
                    z_blk = np.concatenate(z_parts, axis=0)
                dst[r_loc, :, c0:c1] |= f_blk
                z_dst[r_loc, :, c0:c1] |= z_blk

    # Per-antenna fault post-check + live-pixel chan_extend_frac + unified accounting.
    spw_files: dict[int, str] = {}
    per_spw_parallel_pct: dict[int, float] = {}
    tot_flagged = 0
    tot_px = 0
    tot_live_flagged = 0
    tot_live = 0

    for spw_id, arr in sorted(masks.items()):
        z_arr = is_zero_masks[spw_id]
        nrow, npol, nchan = arr.shape
        dead_ant_mask = np.zeros((nrow, npol), dtype=bool)

        if head.bad_ant_pols and nrow > 0:
            spw_rows = ds.row_spw == spw_id
            loc_spw = ds.row_local[spw_rows]
            a1_spw = np.empty(nrow, dtype=np.int64)
            a2_spw = np.empty(nrow, dtype=np.int64)
            a1_spw[loc_spw] = ds.ant1_all[spw_rows]
            a2_spw[loc_spw] = ds.ant2_all[spw_rows]
            for ant_id, pol_id in head.bad_ant_pols:
                if 0 <= pol_id < npol:
                    bad_r = (a1_spw == ant_id) | (a2_spw == ant_id)
                    dead_ant_mask[bad_r, pol_id] = True
                    arr[bad_r, pol_id, :] = True

        # Live pixels exclude exact-zero pixels and dead-antenna (row, pol) slices.
        live = (~z_arr) & (~dead_ant_mask[:, :, None])

        if chan_extend_frac is not None and nrow > 0 and npol > 0 and nchan > 0:
            live_cnt = live.sum(axis=(0, 1))
            live_flg = (arr & live).sum(axis=(0, 1))
            ext_ch = (live_cnt > 0) & (
                live_flg.astype(np.float64) / np.maximum(live_cnt, 1) >= float(chan_extend_frac)
            )
            arr[:, :, ext_ch] = True

        out_p = mdir / f"spw{spw_id}_{mask_label}.npy"
        np.save(out_p, arr)
        spw_files[int(spw_id)] = str(out_p)

        spw_flg = int(arr.sum())
        spw_tot = int(arr.size)
        per_spw_parallel_pct[int(spw_id)] = (
            float(spw_flg) / float(spw_tot) * 100.0 if spw_tot > 0 else 0.0
        )
        tot_flagged += spw_flg
        tot_px += spw_tot
        tot_live += int(live.sum())
        tot_live_flagged += int((arr & live).sum())

    accounting = FlagAccounting(
        label=mask_label,
        parallel_hand_flagged=tot_flagged,
        parallel_hand_total=tot_px,
        parallel_hand_pct=float(tot_flagged) / float(tot_px) * 100.0 if tot_px > 0 else 0.0,
        live_flagged=tot_live_flagged,
        live_total=tot_live,
        live_pct=float(tot_live_flagged) / float(tot_live) * 100.0 if tot_live > 0 else 0.0,
        per_spw_parallel_pct=per_spw_parallel_pct,
    )
    return MaskSet(
        label=mask_label,
        mask_dir=str(mdir),
        spw_files=spw_files,
        accounting=accounting,
        provenance={
            "chan_extend_frac": chan_extend_frac,
            "chunk_size": int(chunk_size),
            "time_window": int(time_window),
            "bad_ant_pols": [[int(a), int(p)] for a, p in head.bad_ant_pols],
        },
    )


__all__ = [
    "HEAD_FORMAT",
    "LEGACY_HEAD_FORMAT",
    "V2HeadConfig",
    "V2LabelHead",
    "build_head_features",
    "load_label_head",
    "macro_f1",
    "predict_head_on_sample",
    "train_perfield_1ant_head",
    "write_head_masks",
]
