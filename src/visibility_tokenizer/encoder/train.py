"""Encoder training loop: 5-style pixel masking and validation early stopping.

V2 is always pol-token native (feature dim 3: amp_feat, cos(dphi), sin(dphi))
with 6D pixel batches ``(B, T, S, NB, P, C)``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch

from .dataset import GroupBatchSampler, V2PixelBatch, V2VisDataset, v2_pixel_batches
from .model import V2ModelConfig, V2PixelTransformer, _coerce_v2_model_cfg, pick_device

V2_STYLES: tuple[str, ...] = ("channel", "baseline", "spw", "pol", "time")
CONFIG_FILENAME: str = "config.json"
WEIGHTS_FILENAME: str = "model.safetensors"
BUNDLE_FORMAT: str = "visibility-tokenizer-v2"


EARLY_STOP_METRICS: tuple[str, ...] = ("val_mse", "val_loss")


@dataclass
class V2TrainConfig:
    """Hyperparameters for v2 training."""

    epochs: int = 100
    groups_per_batch: int = 1
    lr: float = 3e-4
    seed: int = 0
    device: str | None = None
    patience: int | None = 10
    min_improve: float = 0.01
    early_stop_metric: str = "val_mse"


def _pick(valid: torch.Tensor, frac: float, gen: torch.Generator) -> torch.Tensor:
    """Choose ``max(1, round(frac * n))`` valid units uniformly along the last axis."""
    n = valid.sum(dim=-1)
    k = torch.where(
        n > 0,
        torch.round(frac * n.to(torch.float32)).to(torch.int64).clamp(min=1),
        torch.zeros_like(n),
    )
    k = torch.minimum(k, n)
    score = torch.rand(valid.shape, generator=gen, device=valid.device)
    rank = score.masked_fill(~valid, 2.0).argsort(dim=-1).argsort(dim=-1)
    return rank < k[..., None]


def make_v2_pixel_mask(
    batch: V2PixelBatch,
    style: str,
    frac: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Return a ``(B, T, S, NB, P, C)`` bool mask on ``batch.ok.device``.

    Supported styles:
        channel   ``frac`` of valid channel indices per ``(b, s)``
        baseline  ``frac`` of valid baselines per ``b``
        spw       ``frac`` of valid virtual SPW/chunk units per ``b``
        pol       ``frac`` of valid polarisations per ``b``
        time      ``frac`` of valid time instants per ``b``

    At least one valid unit is masked whenever any valid unit exists; padded
    pixels (``~batch.ok``) are never masked.
    """
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"mask frac must be in (0, 1], got {frac}")
    ok = batch.ok
    if ok.ndim != 6:
        raise ValueError(f"expected 6D batch.ok (B,T,S,NB,P,C), got shape {tuple(ok.shape)}")

    if style == "channel":
        valid = ok.any(dim=(1, 3, 4))  # (B, S, C)
        mask = _pick(valid, frac, gen)[:, None, :, None, None, :]
    elif style == "baseline":
        valid = batch.bl_ok & ok.any(dim=(1, 2, 4, 5))  # (B, NB)
        mask = _pick(valid, frac, gen)[:, None, None, :, None, None]
    elif style == "spw":
        valid = ok.any(dim=(1, 3, 4, 5))  # (B, S)
        mask = _pick(valid, frac, gen)[:, None, :, None, None, None]
    elif style == "pol":
        valid = ok.any(dim=(1, 2, 3, 5))  # (B, P)
        mask = _pick(valid, frac, gen)[:, None, None, None, :, None]
    elif style == "time":
        valid = ok.any(dim=(2, 3, 4, 5))  # (B, T)
        mask = _pick(valid, frac, gen)[:, :, None, None, None, None]
    else:
        raise ValueError(f"unknown v2 pixel mask style: {style!r}")

    return mask.expand_as(ok) & ok


def _max_units_per_field(ds: V2VisDataset) -> int:
    fields_list = getattr(ds, "fields", None)
    if not fields_list:
        return 1
    counts = []
    for f in fields_list:
        if hasattr(f, "chunks"):
            counts.append(len(f.chunks))
        elif hasattr(f, "n_chunks"):
            counts.append(int(f.n_chunks))
        elif hasattr(f, "V"):
            counts.append(len(f.V))
        else:
            counts.append(1)
    return max(counts, default=1)


def v2_pixel_styles(
    ds: V2VisDataset, cfg: V2ModelConfig | None = None
) -> tuple[str, ...]:
    """Determine active masking styles for ``ds`` and ``cfg``."""
    n_units = _max_units_per_field(ds)
    group_by_chunk = bool(getattr(ds, "group_by_chunk", True))
    has_spw = n_units > 1 and (not group_by_chunk or (cfg is not None and cfg.spw_context))

    styles: list[str] = ["channel", "baseline"]
    if has_spw:
        styles.append("spw")
    if int(getattr(ds, "npol", 1)) > 1:
        styles.append("pol")
    if (cfg is None or cfg.time_axis) and int(getattr(ds, "time_window", 1)) > 1:
        styles.append("time")
    return tuple(styles)


def v2_recon_loss(
    model: V2PixelTransformer,
    batch: V2PixelBatch,
    mask: torch.Tensor,
    cfg: V2ModelConfig,
    style: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked reconstruction ``(mse, loss)`` over hidden valid pixels.

    When ``cfg.nll`` is True, ``loss`` is the Gaussian heteroscedastic NLL
    ``(mu - x)^2 * exp(-logv) + logv``; otherwise ``loss == mse``.
    """
    mu, logv, _ = model.forward_batch(batch, mask, mask_style=style)
    sq = (mu - batch.x) ** 2
    w = (mask & batch.ok).to(sq.dtype)[..., None]
    n = (w.sum() * sq.shape[-1]).clamp(min=1.0)
    mse = (sq * w).sum() / n
    if cfg.nll:
        if logv is None:
            raise ValueError("cfg.nll=True requires model to return logv")
        loss = ((sq * torch.exp(-logv) + logv) * w).sum() / n
    else:
        loss = mse
    return mse, loss


def improved(cur: float, best: float, min_improve: float) -> bool:
    """True when finite ``cur`` beats ``best`` by at least ``min_improve * |best|``."""
    if not math.isfinite(cur):
        return False
    return best == float("inf") or cur < best - min_improve * abs(best)


def evaluate_v2(
    ds: V2VisDataset,
    model: V2PixelTransformer,
    cfg: V2ModelConfig,
    group_ids: Sequence[int] | None = None,
    groups_per_batch: int = 1,
    device: str | torch.device = "cpu",
    styles: Sequence[str] | None = None,
    seed: int = 12345,
) -> tuple[dict[str, float], dict[str, float]]:
    """Held-out evaluation returning ``(val_mse_by_style, val_loss_by_style)``.

    Uses a deterministic per-evaluation mask generator and preserves the
    model's original ``training`` mode.
    """
    was_training = model.training
    model.eval()
    gids = list(range(ds.n_groups)) if group_ids is None else list(group_ids)
    if len(gids) == 0:
        model.train(was_training)
        raise ValueError("group_ids must be non-empty")
    use_styles = v2_pixel_styles(ds, cfg) if styles is None else tuple(styles)
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    out_mse: dict[str, float] = {}
    out_loss: dict[str, float] = {}
    try:
        with torch.no_grad():
            for style in use_styles:
                tot_mse = torch.zeros((), dtype=torch.float64, device=dev)
                tot_loss = torch.zeros((), dtype=torch.float64, device=dev)
                cnt = 0
                sampler = GroupBatchSampler(
                    len(gids), groups_per_batch, shuffle=False, group_ids=gids
                )
                for batch in v2_pixel_batches(ds, sampler, dev):
                    batch_d = batch.to(dev)
                    mask = make_v2_pixel_mask(batch_d, style, cfg.mask_frac, gen)
                    mse, loss = v2_recon_loss(model, batch_d, mask, cfg, style)
                    tot_mse += mse.detach().to(torch.float64)
                    tot_loss += loss.detach().to(torch.float64)
                    cnt += 1
                out_mse[style] = tot_mse.item() / max(cnt, 1)
                out_loss[style] = tot_loss.item() / max(cnt, 1)
    finally:
        model.train(was_training)

    return out_mse, out_loss


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _resolve_resume_path(resume: str | Path) -> Path:
    p = Path(resume)
    if p.is_file():
        return p
    if p.is_dir():
        for name in ("last.pt", "best.pt", "checkpoint.pt"):
            cand = p / name
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"no resumable checkpoint (last.pt / best.pt / checkpoint.pt) found at {p}"
    )


def train_v2(
    ds: V2VisDataset,
    model_cfg: V2ModelConfig,
    train_cfg: V2TrainConfig,
    *,
    out_dir: str | Path | None = None,
    epoch_end: Callable[[int, V2PixelTransformer, str], None] | None = None,
    val_ds: V2VisDataset | None = None,
    val_groups: Sequence[int] | None = None,
    extra_meta: dict[str, Any] | None = None,
    resume: str | Path | None = None,
) -> V2PixelTransformer:
    """Train ``V2PixelTransformer`` with 5-style masking, per-epoch ``last.pt``
    checkpointing, resume support, and validation early stopping.

    - When ``val_ds`` is provided:
      * Evaluates held-out ``val_mse`` and ``val_loss`` per style every epoch.
      * Logs held-out ``val_mse`` per style (and mean) every epoch.
      * Overwrites ``<out_dir>/best.pt`` whenever mean held-out ``val_mse`` improves.
      * Tracks early stopping (``train_cfg.patience``) on per-style
        ``train_cfg.early_stop_metric`` (``"val_mse"`` default, or ``"val_loss"``).
    - When ``val_ds is None``:
      * Overwrites ``<out_dir>/best.pt`` whenever mean training loss improves.
      * Tracks early stopping (``train_cfg.patience``) on per-style training loss.
    - When ``out_dir`` is provided:
      * Atomically overwrites ``<out_dir>/last.pt`` every epoch with model weights,
        optimizer state, epoch counter, early-stopping state, RNG states, and history.
    - When ``resume`` is provided:
      * Loads weights (and optimizer, epoch, early-stopping, RNG, and history state
        when present) from the checkpoint or run directory and continues from
        ``epoch + 1``.
    """
    if ds.n_groups < 1:
        raise ValueError("ds must have at least 1 group")
    if train_cfg.early_stop_metric not in EARLY_STOP_METRICS:
        raise ValueError(
            f"early_stop_metric must be one of {EARLY_STOP_METRICS}, "
            f"got {train_cfg.early_stop_metric!r}"
        )

    torch.manual_seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)
    device = pick_device(train_cfg.device)
    dev = torch.device(device)

    styles = v2_pixel_styles(ds, model_cfg)
    model = V2PixelTransformer(model_cfg).to(dev)
    mrng = torch.Generator(device=dev).manual_seed(train_cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr)
    sampler = GroupBatchSampler(
        ds.n_groups, train_cfg.groups_per_batch, shuffle=True, seed=train_cfg.seed
    )

    best_es: dict[str, float] = {s: float("inf") for s in styles}
    stale: dict[str, int] = {s: 0 for s in styles}
    best_ckpt_metric = float("inf")
    best_epoch: int | None = None
    history: list[dict[str, Any]] = []
    start_epoch = 0

    if resume is not None:
        resume_path = _resolve_resume_path(resume)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "model_cfg" in ck and isinstance(ck["model_cfg"], dict):
            ck_cfg = _coerce_v2_model_cfg(ck["model_cfg"])
            if ck_cfg != model_cfg:
                raise ValueError(
                    f"resume checkpoint {resume_path} model_cfg differs from requested "
                    f"model_cfg:\n  checkpoint: {ck_cfg}\n  requested:  {model_cfg}"
                )
        model.load_state_dict(ck["state_dict"], strict=True)

        has_opt = "optimizer_state_dict" in ck and ck["optimizer_state_dict"] is not None
        if has_opt:
            opt.load_state_dict(ck["optimizer_state_dict"])

        if ck.get("epoch") is not None:
            start_epoch = int(ck["epoch"]) + 1
        ck_best_metric = ck.get("best_metric", ck.get("best_val_mse"))
        if ck_best_metric is not None and math.isfinite(float(ck_best_metric)):
            best_ckpt_metric = float(ck_best_metric)
        if ck.get("best_epoch") is not None:
            best_epoch = int(ck["best_epoch"])
        elif ck.get("epoch") is not None:
            best_epoch = int(ck["epoch"])

        ck_es_metric = ck.get("early_stop_metric")
        if (
            ck_es_metric == train_cfg.early_stop_metric
            and isinstance(ck.get("best_es"), dict)
            and all(s in ck["best_es"] for s in styles)
            and isinstance(ck.get("stale"), dict)
            and all(s in ck["stale"] for s in styles)
        ):
            best_es = {s: float(ck["best_es"][s]) for s in styles}
            stale = {s: int(ck["stale"][s]) for s in styles}
        else:
            seed_src = (
                ck.get("val_mse_by_style")
                if train_cfg.early_stop_metric == "val_mse"
                else ck.get("val_loss_by_style")
            )
            if isinstance(seed_src, dict) and all(s in seed_src for s in styles):
                best_es = {s: float(seed_src[s]) for s in styles}
            stale = {s: 0 for s in styles}

        if isinstance(ck.get("history"), list):
            history = list(ck["history"])
        if isinstance(ck.get("rng_bit_generator_state"), dict):
            rng.bit_generator.state = ck["rng_bit_generator_state"]
        if isinstance(ck.get("mrng_state"), torch.Tensor):
            try:
                mrng.set_state(ck["mrng_state"].to("cpu", dtype=torch.uint8))
            except RuntimeError:
                pass

        model._best_epoch = best_epoch
        model._best_metric = best_ckpt_metric
        model._history = history
        print(
            f"resumed from {resume_path} at epoch {start_epoch} "
            f"(best_epoch={best_epoch}, best_metric={best_ckpt_metric:.4f}, "
            f"opt_restored={has_opt}, es_metric={train_cfg.early_stop_metric})",
            flush=True,
        )

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for ep in range(start_epoch, train_cfg.epochs):
        model.train()
        sampler.set_epoch(ep)
        tot_d = {s: torch.zeros((), dtype=torch.float64, device=dev) for s in styles}
        cnt = {s: 0 for s in styles}

        for batch in v2_pixel_batches(ds, sampler, dev):
            style = styles[int(rng.integers(len(styles)))]
            batch_d = batch.to(dev)
            mask = make_v2_pixel_mask(batch_d, style, model_cfg.mask_frac, mrng)
            mse, loss = v2_recon_loss(model, batch_d, mask, model_cfg, style)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_d[style] += loss.detach().to(torch.float64)
            cnt[style] += 1
            del mse, loss, mask, batch_d

        train_loss_by_style = {
            s: (tot_d[s].item() / cnt[s]) if cnt[s] > 0 else float("nan")
            for s in styles
        }
        active = [v for v in train_loss_by_style.values() if math.isfinite(v)]
        mean_train_loss = float(np.mean(active)) if active else float("inf")

        line = f"epoch {ep:3d}  " + "  ".join(
            f"{s} {(tot_d[s].item() / max(cnt[s], 1)):.4f}" for s in styles
        )

        val_mse_by_style: dict[str, float] | None = None
        val_loss_by_style: dict[str, float] | None = None
        mean_val_mse: float | None = None

        if val_ds is not None:
            val_mse_by_style, val_loss_by_style = evaluate_v2(
                val_ds,
                model,
                model_cfg,
                group_ids=val_groups,
                groups_per_batch=train_cfg.groups_per_batch,
                device=dev,
                styles=styles,
            )
            mean_val_mse = float(np.mean(list(val_mse_by_style.values())))
            line += "  | val " + "  ".join(
                f"{s} {val_loss_by_style[s]:.4f}" for s in styles
            )
            line += (
                "  | val_mse "
                + "  ".join(f"{s} {val_mse_by_style[s]:.4f}" for s in styles)
                + f" (mean {mean_val_mse:.4f})"
            )

        if train_cfg.patience is not None:
            for s in styles:
                if val_ds is not None:
                    cur = (
                        val_mse_by_style[s]
                        if train_cfg.early_stop_metric == "val_mse"
                        else val_loss_by_style[s]
                    )
                else:
                    if cnt[s] == 0:
                        continue
                    cur = train_loss_by_style[s]
                if improved(cur, best_es[s], train_cfg.min_improve):
                    best_es[s] = cur
                    stale[s] = 0
                else:
                    stale[s] += 1
            line += "  | stale " + " ".join(f"{s} {stale[s]}" for s in styles)

        model._last_train_loss = mean_train_loss
        model._last_train_loss_by_style = train_loss_by_style
        model._last_val_mse = mean_val_mse
        model._last_val_mse_by_style = val_mse_by_style
        model._last_val_loss_by_style = val_loss_by_style

        ckpt_metric = mean_val_mse if mean_val_mse is not None else mean_train_loss
        is_best = math.isfinite(ckpt_metric) and ckpt_metric < best_ckpt_metric
        if is_best:
            best_ckpt_metric = float(ckpt_metric)
            best_epoch = ep
            model._best_epoch = best_epoch
            model._best_metric = best_ckpt_metric

        history.append(
            {
                "epoch": ep,
                "train_loss": mean_train_loss,
                "train_loss_by_style": dict(train_loss_by_style),
                "val_mse": mean_val_mse,
                "val_mse_by_style": (
                    dict(val_mse_by_style) if val_mse_by_style is not None else None
                ),
                "val_loss_by_style": (
                    dict(val_loss_by_style) if val_loss_by_style is not None else None
                ),
                "stale": dict(stale),
                "is_best": is_best,
            }
        )
        model._history = history

        if out_path is not None:
            ckpt_payload: dict[str, Any] = {
                "format": BUNDLE_FORMAT,
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "optimizer_state_dict": opt.state_dict(),
                "model_cfg": asdict(model_cfg),
                "train_cfg": asdict(train_cfg),
                "early_stop_metric": train_cfg.early_stop_metric,
                "epoch": ep,
                "best_epoch": best_epoch,
                "best_metric": best_ckpt_metric,
                "best_val_mse": mean_val_mse,
                "val_mse_by_style": val_mse_by_style,
                "val_loss_by_style": val_loss_by_style,
                "train_loss": mean_train_loss,
                "train_loss_by_style": train_loss_by_style,
                "best_es": dict(best_es),
                "stale": dict(stale),
                "rng_bit_generator_state": rng.bit_generator.state,
                "mrng_state": mrng.get_state().detach().cpu(),
                "history": history,
            }
            if extra_meta:
                ckpt_payload.update(extra_meta)
            if is_best:
                _atomic_torch_save(ckpt_payload, out_path / "best.pt")
            _atomic_torch_save(ckpt_payload, out_path / "last.pt")

        print(line, flush=True)
        if epoch_end is not None:
            epoch_end(ep, model, line)

        if train_cfg.patience is not None and all(
            stale[s] >= train_cfg.patience for s in styles
        ):
            print(
                f"stopped: every style flat for {train_cfg.patience} epochs "
                f"(metric={train_cfg.early_stop_metric}, "
                f"min improvement {train_cfg.min_improve:.0%})",
                flush=True,
            )
            break

    return model


__all__ = [
    "V2TrainConfig",
    "evaluate_v2",
    "improved",
    "make_v2_pixel_mask",
    "train_v2",
    "v2_pixel_styles",
    "v2_recon_loss",
]
