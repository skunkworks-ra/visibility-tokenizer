"""Pixel-token axial transformer encoder and portable safetensors bundle I/O.

Preserves exact ``safetensors`` state_dict compatibility with the frozen
``v2_run1_T5_C64_continuum_ratio`` bundle (format ``"visibility-tokenizer-v2"``).
100% CASA-free and AOFlagger-free.
"""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

N_FEAT = 3
EVAL_ATTN_SCORE_BUDGET = 64_000_000
EVAL_TOKEN_BUDGET = 131_072

CONFIG_FILENAME: str = "config.json"
WEIGHTS_FILENAME: str = "model.safetensors"
BUNDLE_FORMAT: str = "visibility-tokenizer-v2"


@dataclass
class V2ModelConfig:
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ffn_dim: int = 256
    enc_dim: int = 32
    dec_dim: int = 32
    mask_frac: float = 0.3
    nll: bool = True
    n_pos_freq: int = 8
    n_rank_freq: int = 8
    rank_period: int = 32
    chan_periods: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
    min_chan_period: int = 8
    time_axis: bool = True
    time_periods: tuple[float, ...] = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
    meta_rel: bool = True
    bl_periods: tuple[float, ...] = (100.0, 300.0, 1000.0, 3000.0, 10000.0)
    el_periods: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0)
    dec_meta: bool = True
    spw_context: bool = True
    latent_dim: int = 16
    grad_ckpt: bool = True
    amp_mode: str = "continuum_ratio"
    chunk_size: int = 128

    def __post_init__(self) -> None:
        self.chan_periods = tuple(int(p) for p in self.chan_periods)
        self.time_periods = tuple(float(p) for p in self.time_periods)
        self.bl_periods = tuple(float(p) for p in self.bl_periods)
        self.el_periods = tuple(float(p) for p in self.el_periods)
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be positive and divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if not any(p >= self.min_chan_period for p in self.chan_periods):
            raise ValueError(
                f"min_chan_period={self.min_chan_period} filters out all chan_periods={self.chan_periods}"
            )
        if self.amp_mode not in ("continuum_ratio", "global_sigma"):
            raise ValueError(
                f"amp_mode must be 'continuum_ratio' or 'global_sigma', got {self.amp_mode!r}"
            )


def fourier(x: torch.Tensor, n: int, period: float = 1.0) -> torch.Tensor:
    """cos/sin of 2*pi*k*x/period for k = 1..n. Returns ``x.shape + (2*n,)``."""
    k = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
    a = 2.0 * math.pi * x[..., None].float() * k / period
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


def fourier_periods(x: torch.Tensor, periods: tuple[int | float, ...]) -> torch.Tensor:
    """cos/sin of 2*pi*x/p for each period p. Returns ``x.shape + (2*len(periods),)``."""
    p = torch.tensor(periods, device=x.device, dtype=torch.float32)
    a = 2.0 * math.pi * x[..., None].float() / p
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class AxisBlock(nn.Module):
    """Pre-norm axial attention + FFN over axis -2 of ``(N, L, d)``."""

    def __init__(
        self,
        cfg: V2ModelConfig,
        n_rel: int,
        scalar_rel: bool,
        n_extra: int = 0,
        short: bool = False,
    ) -> None:
        super().__init__()
        self.short = short
        self.n_rel = n_rel
        self.n_extra = n_extra
        self.scalar_rel = scalar_rel

        d, h = cfg.d_model, cfg.n_heads
        self.h = h
        self.hd = d // h

        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ffn_dim),
            nn.GELU(),
            nn.Linear(cfg.ffn_dim, d),
        )
        self.w = nn.Parameter(torch.zeros(h, 1 if scalar_rel else n_rel // 2))
        if n_extra:
            self.w2 = nn.Parameter(torch.zeros(h, n_extra // 2))
        self.eval_score_budget: int = EVAL_ATTN_SCORE_BUDGET
        self.eval_token_budget: int = EVAL_TOKEN_BUDGET

    def _forward_chunk(
        self,
        x: torch.Tensor,
        rel: torch.Tensor,
        key_ok: torch.Tensor,
    ) -> torch.Tensor:
        N, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(N, L, self.h, self.hd).transpose(1, 2)
        k = k.view(N, L, self.h, self.hd).transpose(1, 2)
        v = v.view(N, L, self.h, self.hd).transpose(1, 2)

        s = math.sqrt(self.hd)
        w = self.w * s
        if self.scalar_rel:
            n_primary = rel.shape[-1] - self.n_extra
            w = w.expand(-1, n_primary)
        else:
            w = w.repeat(1, 2)
        if self.n_extra:
            w = torch.cat([w, (self.w2 * s).repeat(1, 2)], dim=1)

        r = rel[:, None].expand(-1, self.h, -1, -1)
        qr = r * w[None, :, None, :]
        if rel.shape[0] != N:
            r = r.expand(N, -1, -1, -1)
            qr = qr.expand(N, -1, -1, -1)
        q2 = torch.cat([q, qr], dim=-1)
        k2 = torch.cat([k, r], dim=-1)

        key_ok = key_ok | ~key_ok.any(-1, keepdim=True)
        with sdpa_kernel(SDPBackend.MATH) if self.short else nullcontext():
            o = F.scaled_dot_product_attention(
                q2,
                k2,
                v,
                attn_mask=key_ok[:, None, None, :],
                scale=1.0 / s,
            )
        x = x + self.proj(o.transpose(1, 2).reshape(N, L, d))
        return x + self.ffn(self.ln2(x))

    def forward(
        self,
        x: torch.Tensor,
        rel: torch.Tensor,
        key_ok: torch.Tensor,
    ) -> torch.Tensor:
        N, L, _ = x.shape
        if not self.training and N > 1 and L > 0:
            chunk_n = N
            if self.eval_score_budget > 0 and N * L * L > self.eval_score_budget:
                chunk_n = min(chunk_n, max(1, self.eval_score_budget // (L * L)))
            if self.eval_token_budget > 0 and N * L > self.eval_token_budget:
                chunk_n = min(chunk_n, max(1, self.eval_token_budget // L))
            if chunk_n < N:
                rel_bcast = rel.shape[0] == 1
                out = torch.empty_like(x)
                for i in range(0, N, chunk_n):
                    j = min(i + chunk_n, N)
                    out[i:j] = self._forward_chunk(
                        x[i:j],
                        rel if rel_bcast else rel[i:j],
                        key_ok[i:j],
                    )
                return out
        return self._forward_chunk(x, rel, key_ok)


class V2PixelTransformer(nn.Module):
    """Pol-token native axial transformer for chunked radio visibilities."""

    def __init__(self, cfg: V2ModelConfig | None = None) -> None:
        super().__init__()
        cfg = V2ModelConfig() if cfg is None else cfg
        self.cfg = cfg
        self.n_feat = N_FEAT

        self.enc = nn.Sequential(
            nn.Linear(N_FEAT, cfg.enc_dim),
            nn.GELU(),
            nn.Linear(cfg.enc_dim, cfg.d_model),
        )
        self.mask_tok = nn.Parameter(torch.zeros(cfg.d_model))

        if cfg.spw_context:
            self.ctx_enc = nn.Sequential(
                nn.Linear(N_FEAT, cfg.enc_dim),
                nn.GELU(),
                nn.Linear(cfg.enc_dim, cfg.d_model),
            )

        self.enc_chan_periods = tuple(p for p in cfg.chan_periods if p >= cfg.min_chan_period)
        nc = 2 * len(self.enc_chan_periods)
        nr = 2 * cfg.n_rank_freq
        nm = 2 * (len(cfg.bl_periods) + 2 * len(cfg.el_periods)) if cfg.meta_rel else 0
        nt = 2 * len(cfg.time_periods)

        self.layers = nn.ModuleList(
            nn.ModuleList(
                [
                    AxisBlock(cfg, nc, False),
                    AxisBlock(cfg, 0, True, nm),
                    AxisBlock(cfg, nr, False, short=True),
                ]
                + ([AxisBlock(cfg, nt, False, short=True)] if cfg.time_axis else [])
                + [AxisBlock(cfg, 0, True, short=True)]
            )
            for _ in range(cfg.n_layers)
        )

        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.out_dim = cfg.latent_dim if cfg.latent_dim > 0 else cfg.d_model
        if cfg.latent_dim > 0:
            self.to_latent = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.latent_dim),
                nn.LayerNorm(cfg.latent_dim),
            )

        n_out = N_FEAT * (2 if cfg.nll else 1)
        if cfg.dec_meta:
            n_sc = 2 * 2 * len(cfg.chan_periods) + 2 * cfg.n_pos_freq
            self.dec_h = nn.Linear(self.out_dim, cfg.dec_dim)
            self.dec_sc = nn.Linear(n_sc, cfg.dec_dim, bias=False)
            self.dec_t = nn.Linear(2 * len(cfg.time_periods), cfg.dec_dim, bias=False)
            self.dec_o = nn.Linear(cfg.dec_dim, n_out)
        else:
            self.dec = nn.Sequential(
                nn.Linear(self.out_dim, cfg.dec_dim),
                nn.GELU(),
                nn.Linear(cfg.dec_dim, n_out),
            )

    def _run(
        self,
        blk: AxisBlock,
        h: torch.Tensor,
        rel: torch.Tensor,
        key_ok: torch.Tensor,
    ) -> torch.Tensor:
        if self.training and self.cfg.grad_ckpt:
            return torch.utils.checkpoint.checkpoint(
                blk, h, rel, key_ok, use_reentrant=False
            )
        return blk(h, rel, key_ok)

    def forward(
        self,
        x: torch.Tensor,
        ok: torch.Tensor,
        ant_slot: torch.Tensor,
        bl_ok: torch.Tensor,
        rank: torch.Tensor,
        mask: torch.Tensor,
        t_scan: torch.Tensor | None = None,
        bl_len: torch.Tensor | None = None,
        el: torch.Tensor | None = None,
        nchan: torch.Tensor | None = None,
        bb_frac: torch.Tensor | None = None,
        spw_ctx: torch.Tensor | None = None,
        spw_ctx_ok: torch.Tensor | None = None,
        spw_ctx_rank: torch.Tensor | None = None,
        mask_style: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        cfg = self.cfg
        if x.ndim != 7 or x.shape[-1] != N_FEAT:
            raise ValueError(
                f"Expected x with shape (B, T, S, NB, P, C, {N_FEAT}), got {tuple(x.shape)}"
            )
        if cfg.meta_rel and (bl_len is None or el is None):
            raise ValueError("meta_rel=True requires bl_len and el")
        if cfg.time_axis and t_scan is None:
            raise ValueError("time_axis=True requires t_scan")
        if cfg.dec_meta and (nchan is None or bb_frac is None or t_scan is None):
            raise ValueError("dec_meta=True requires nchan, bb_frac, and t_scan")

        use_ctx = cfg.spw_context and spw_ctx is not None
        if use_ctx and (spw_ctx_ok is None or spw_ctx_rank is None):
            raise ValueError("spw_ctx requires spw_ctx_ok and spw_ctx_rank")

        B, T, S, NB, P, C, Fx = x.shape
        Bt = B * T
        d = cfg.d_model

        obs = ok & ~mask
        x_bt = x.reshape(Bt, S, NB, P, C, Fx)
        ok_bt = ok.reshape(Bt, S, NB, P, C)
        mask_bt = mask.reshape(Bt, S, NB, P, C)
        obs_bt = obs.reshape(Bt, S, NB, P, C)

        x_bt = torch.where(obs_bt[..., None], x_bt, torch.zeros_like(x_bt))
        h = self.enc(x_bt)
        h = torch.where(mask_bt[..., None], self.mask_tok.expand_as(h), h)

        chan_rel = fourier_periods(
            torch.arange(C, device=x.device), self.enc_chan_periods
        )[None]

        n_ant = int(ant_slot.max().item()) + 1 if ant_slot.numel() > 0 else 1
        ant_rel = F.one_hot(ant_slot, n_ant).sum(2).float()
        ant_rel = ant_rel[:, None].expand(B, T, NB, -1).reshape(Bt, NB, -1)
        if cfg.meta_rel:
            assert bl_len is not None and el is not None
            meta = torch.cat(
                [
                    fourier_periods(bl_len, cfg.bl_periods),
                    fourier_periods(el[..., 0], cfg.el_periods),
                    fourier_periods(el[..., 1], cfg.el_periods),
                ],
                dim=-1,
            )
            parts = meta.split(
                [
                    2 * len(cfg.bl_periods),
                    2 * len(cfg.el_periods),
                    2 * len(cfg.el_periods),
                ],
                dim=-1,
            )
            meta = torch.cat(
                [p[..., : p.shape[-1] // 2] for p in parts]
                + [p[..., p.shape[-1] // 2 :] for p in parts],
                dim=-1,
            )
            ant_rel = torch.cat([ant_rel, meta.reshape(Bt, NB, -1)], dim=-1)
        ant_rel = ant_rel[:, None].expand(Bt, S * P * C, NB, -1).reshape(
            Bt * S * P * C, NB, -1
        )

        if use_ctx:
            assert spw_ctx is not None and spw_ctx_ok is not None and spw_ctx_rank is not None
            S_all = spw_ctx.shape[2]
            ctx_in = torch.where(spw_ctx_ok[..., None], spw_ctx, torch.zeros_like(spw_ctx))
            ctx_h = self.ctx_enc(ctx_in).reshape(Bt, S_all, NB, P, d).permute(0, 2, 3, 1, 4)

            spw_valid = ok.any(dim=(1, 3, 4, 5))
            if mask_style == "spw":
                spw_hidden = spw_valid & ~obs.any(dim=(1, 3, 4, 5))
            else:
                spw_hidden = torch.zeros((B, S), dtype=torch.bool, device=x.device)

            rank_match = spw_ctx_rank[:, :, None] == rank[:, None, :]
            ctx_rank_hidden = (rank_match & spw_hidden[:, None, :]).any(-1)

            slice_has_masked = (mask & ok).any(-1) & spw_valid[:, None, :, None, None]
            ctx_slice_masked = (
                rank_match[:, None, :, :, None, None] & slice_has_masked[:, :, None, :, :, :]
            ).any(dim=3)

            self_ok = torch.ones((Bt, NB, P, 1), dtype=torch.bool, device=x.device)
            ks_ctx: list[torch.Tensor] = []
            rel_ctx: list[torch.Tensor] = []
            for si in range(S):
                slice_ok = ok[:, :, si].any(-1)
                slice_allow = obs[:, :, si].any(-1) | (
                    spw_hidden[:, si][:, None, None, None] & slice_ok
                )
                rank_allow = (spw_ctx_rank != rank[:, si : si + 1]) & ~ctx_rank_hidden
                allow_si = (
                    spw_ctx_ok
                    & ~ctx_slice_masked
                    & slice_allow[:, :, None, :, :]
                    & rank_allow[:, None, :, None, None]
                )
                allow_si = allow_si.reshape(Bt, S_all, NB, P).permute(0, 2, 3, 1)
                ks_ctx.append(
                    torch.cat([self_ok, allow_si], dim=-1).reshape(Bt * NB * P, 1 + S_all)
                )
                ranks_si = torch.cat([rank[:, si : si + 1], spw_ctx_rank], dim=1)
                rc = fourier(ranks_si, cfg.n_rank_freq, period=cfg.rank_period)
                rel_ctx.append(
                    rc[:, None, None, None]
                    .expand(B, T, NB, P, 1 + S_all, -1)
                    .reshape(Bt * NB * P, 1 + S_all, -1)
                )

            pool_m = torch.where(
                obs_bt.any(-1, keepdim=True), obs_bt, ok_bt
            ).float()[..., None]
            pool_den = pool_m.sum(-2).clamp(min=1.0)
        else:
            rank_rel = fourier(rank, cfg.n_rank_freq, period=cfg.rank_period)
            rank_rel = rank_rel[:, None].expand(B, T, S, -1).reshape(Bt, S, -1)
            rank_rel = rank_rel[:, None].expand(Bt, NB * P * C, S, -1).reshape(
                Bt * NB * P * C, S, -1
            )

        if cfg.time_axis:
            assert t_scan is not None
            time_rel = fourier_periods(t_scan, cfg.time_periods)
            time_rel = time_rel[:, None].expand(B, S * NB * P * C, T, -1).reshape(
                B * S * NB * P * C, T, -1
            )
            kt = (
                ok_bt.view(B, T, S, NB, P, C)
                .permute(0, 2, 3, 4, 5, 1)
                .reshape(B * S * NB * P * C, T)
            )

        pol_rel = torch.eye(P, device=x.device, dtype=torch.float32)[None]

        for blks in self.layers:
            chan_blk, bl_blk, spw_blk = blks[0], blks[1], blks[2]

            h = self._run(
                chan_blk,
                h.reshape(Bt * S * NB * P, C, d),
                chan_rel,
                ok_bt.reshape(Bt * S * NB * P, C),
            ).view(Bt, S, NB, P, C, d)

            hb = h.permute(0, 1, 3, 4, 2, 5).reshape(Bt * S * P * C, NB, d)
            kb = ok_bt.permute(0, 1, 3, 4, 2).reshape(Bt * S * P * C, NB)
            h = (
                self._run(bl_blk, hb, ant_rel, kb)
                .view(Bt, S, P, C, NB, d)
                .permute(0, 1, 4, 2, 3, 5)
            )

            if use_ctx:
                q_spw = (h * pool_m).sum(-2) / pool_den
                deltas = []
                for si in range(S):
                    q_si = q_spw[:, si]
                    seq = torch.cat([q_si.unsqueeze(3), ctx_h], dim=3).reshape(
                        Bt * NB * P, 1 + S_all, d
                    )
                    seq = torch.where(ks_ctx[si][..., None], seq, torch.zeros_like(seq))
                    out_si = self._run(spw_blk, seq, rel_ctx[si], ks_ctx[si])[:, 0].view(
                        Bt, NB, P, d
                    )
                    deltas.append((out_si - q_si).unsqueeze(-2))
                h = h + torch.stack(deltas, dim=1)
            else:
                hs = h.permute(0, 2, 3, 4, 1, 5).reshape(Bt * NB * P * C, S, d)
                ks = ok_bt.permute(0, 2, 3, 4, 1).reshape(Bt * NB * P * C, S)
                h = (
                    self._run(spw_blk, hs, rank_rel, ks)
                    .view(Bt, NB, P, C, S, d)
                    .permute(0, 4, 1, 2, 3, 5)
                )

            idx = 3
            if cfg.time_axis:
                ht = (
                    h.reshape(B, T, S, NB, P, C, d)
                    .permute(0, 2, 3, 4, 5, 1, 6)
                    .reshape(-1, T, d)
                )
                h = (
                    self._run(blks[idx], ht, time_rel, kt)
                    .view(B, S, NB, P, C, T, d)
                    .permute(0, 5, 1, 2, 3, 4, 6)
                    .reshape(Bt, S, NB, P, C, d)
                )
                idx += 1

            hp = h.permute(0, 1, 2, 4, 3, 5).reshape(Bt * S * NB * C, P, d)
            kp = ok_bt.permute(0, 1, 2, 4, 3).reshape(Bt * S * NB * C, P)
            h = (
                self._run(blks[idx], hp, pol_rel, kp)
                .view(Bt, S, NB, C, P, d)
                .permute(0, 1, 2, 4, 3, 5)
            )
            h = h.contiguous()

        h = self.ln_out(h)
        if cfg.latent_dim > 0:
            h = self.to_latent(h)
        h = h.view(B, T, S, NB, P, C, self.out_dim)

        if cfg.dec_meta:
            assert nchan is not None and bb_frac is not None and t_scan is not None
            lo = torch.arange(C, device=x.device)
            hi = nchan[..., None] - 1 - lo
            sc = torch.cat(
                [
                    fourier_periods(lo, cfg.chan_periods).expand(B, S, C, -1),
                    fourier_periods(hi, cfg.chan_periods),
                    fourier(bb_frac, cfg.n_pos_freq),
                ],
                dim=-1,
            )
            m = (
                self.dec_sc(sc)[:, None, :, None, None]
                + self.dec_t(fourier_periods(t_scan, cfg.time_periods))[
                    :, :, None, None, None, None
                ]
            )
            out = self.dec_o(F.gelu(self.dec_h(h) + m))
        else:
            out = self.dec(h)

        if cfg.nll:
            mu = out[..., :N_FEAT]
            logv = out[..., N_FEAT:].clamp(-6.0, 6.0)
        else:
            mu = out
            logv = None
        return mu, logv, h

    def forward_batch(
        self,
        batch: Any,
        mask: torch.Tensor,
        mask_style: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Convenience wrapper calling ``forward`` from a ``V2PixelBatch``."""
        return self.forward(
            batch.x,
            batch.ok,
            batch.ant_slot,
            batch.bl_ok,
            batch.rank,
            mask,
            t_scan=batch.t_scan,
            bl_len=batch.bl_len,
            el=batch.el,
            nchan=batch.nchan,
            bb_frac=batch.bb_frac,
            spw_ctx=batch.spw_ctx,
            spw_ctx_ok=batch.spw_ctx_ok,
            spw_ctx_rank=batch.spw_ctx_rank,
            mask_style=mask_style,
        )


def pick_device(requested: str | None = None) -> str:
    """Pick the CUDA device with the most free memory, or ``'cpu'`` when requested."""
    if requested == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError(
            "no CUDA device; training and extraction default to GPU "
            "(use the pixi dev env, or pass --device cpu)"
        )
    if requested:
        return requested
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return f"cuda:{int(np.argmax(free))}"


def _coerce_v2_model_cfg(raw: dict[str, Any]) -> V2ModelConfig:
    valid = {f.name: f.default for f in fields(V2ModelConfig)}
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in valid:
            continue
        if isinstance(valid[k], tuple) and isinstance(v, list):
            cleaned[k] = tuple(v)
        else:
            cleaned[k] = v
    return V2ModelConfig(**cleaned)


def save_bundle(
    model: V2PixelTransformer,
    cfg: V2ModelConfig,
    out_dir: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Export a portable ``config.json + model.safetensors`` v2 bundle."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "model_cfg": asdict(cfg),
        "meta": dict(meta) if meta is not None else {},
    }
    (out / CONFIG_FILENAME).write_text(json.dumps(payload, indent=2) + "\n")
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(out / WEIGHTS_FILENAME))
    return out


def load_bundle(
    bundle_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[V2PixelTransformer, V2ModelConfig, dict[str, Any]]:
    """Load a portable ``config.json + model.safetensors`` v2 bundle (or a
    ``best.pt`` / run directory checkpoint) in eval mode."""
    from safetensors.torch import load_file

    folder = Path(bundle_dir)
    if folder.is_file() and folder.suffix == ".pt":
        ck = torch.load(folder, map_location="cpu", weights_only=False)
        cfg = _coerce_v2_model_cfg(ck["model_cfg"])
        model = V2PixelTransformer(cfg)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.to(device).eval()
        meta = {
            "epoch": ck.get("best_epoch", ck.get("epoch")),
            "best_val_mse": ck.get("best_val_mse"),
            "source": str(folder),
        }
        return model, cfg, meta

    cfg_path = folder / CONFIG_FILENAME
    wt_path = folder / WEIGHTS_FILENAME
    if not cfg_path.exists() or not wt_path.exists():
        pt_cand = folder / "best.pt"
        if pt_cand.exists():
            return load_bundle(pt_cand, device=device)
        raise FileNotFoundError(
            f"v2 bundle in {folder} must contain both {CONFIG_FILENAME} and {WEIGHTS_FILENAME}"
        )

    payload = json.loads(cfg_path.read_text())
    fmt = payload.get("format")
    if fmt != BUNDLE_FORMAT or "model_cfg" not in payload:
        raise ValueError(
            f"unsupported or incomplete bundle config: format={fmt!r}, "
            f"expected {BUNDLE_FORMAT!r} with 'model_cfg'"
        )

    cfg = _coerce_v2_model_cfg(payload["model_cfg"])
    state_dict = load_file(str(wt_path), device="cpu")
    model = V2PixelTransformer(cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    meta = dict(payload.get("meta") or {})
    meta["source"] = str(folder)
    return model, cfg, meta


save_v2_bundle = save_bundle
load_v2_bundle = load_bundle


__all__ = [
    "BUNDLE_FORMAT",
    "CONFIG_FILENAME",
    "EVAL_ATTN_SCORE_BUDGET",
    "EVAL_TOKEN_BUDGET",
    "N_FEAT",
    "WEIGHTS_FILENAME",
    "AxisBlock",
    "V2ModelConfig",
    "V2PixelTransformer",
    "fourier",
    "fourier_periods",
    "load_bundle",
    "load_v2_bundle",
    "pick_device",
    "save_bundle",
    "save_v2_bundle",
]
