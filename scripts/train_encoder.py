"""Train the visibility encoder and write a portable bundle.

Usage:
    pixi run -e dev python scripts/train_encoder.py <native_dir> [<native_dir> ...] \
        --val-native-dir <native_dir> --out <out_dir>

Native dirs are written by ``visibility_tokenizer.ms.extract.extract_field_native``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import torch

from visibility_tokenizer.encoder import (
    AMP_MODES,
    V2ModelConfig,
    V2PixelTransformer,
    V2VisDataset,
    collate_v2_pixels,
    pick_device,
    save_v2_bundle,
)
from visibility_tokenizer.encoder.train import (
    EARLY_STOP_METRICS,
    V2TrainConfig,
    make_v2_pixel_mask,
    train_v2,
    v2_pixel_styles,
    v2_recon_loss,
)


def git_commit() -> str:
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def _field_stats(ds: V2VisDataset) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for f in getattr(ds, "fields", []):
        name = str(getattr(f, "name", len(out)))
        entry: dict[str, float] = {}
        if hasattr(f, "sigma"):
            entry["sigma"] = float(f.sigma)
        if hasattr(f, "ref") and getattr(f, "ref") is not None:
            entry["ref"] = float(f.ref)
        out[name] = entry
    return out


def check_one_group(
    ds: V2VisDataset,
    model_cfg: V2ModelConfig,
    train_cfg: V2TrainConfig,
    out_dir: Path,
    trace: bool = False,
) -> dict[str, Any]:
    """Run one forward + backward pass per active masking style on one batch.

    Writes ``check.json`` into ``out_dir`` and prints it to stdout.
    """
    device = pick_device(train_cfg.device)
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"

    model = V2PixelTransformer(model_cfg).to(dev)
    model.train()
    styles = v2_pixel_styles(ds, model_cfg)
    gen = torch.Generator(device=dev).manual_seed(train_cfg.seed)

    gids = list(range(min(train_cfg.groups_per_batch, ds.n_groups)))
    t0 = time.perf_counter()
    batch = collate_v2_pixels(ds, gids, device=device)
    if is_cuda:
        torch.cuda.synchronize(dev)
    t_collate = time.perf_counter() - t0

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    res: dict[str, Any] = {
        "device": device,
        "device_name": torch.cuda.get_device_name(dev) if is_cuda else "cpu",
        "groups_in_batch": len(gids),
        "batch_shape": list(batch.x.shape),
        "n_groups": int(ds.n_groups),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "amp_mode": model_cfg.amp_mode,
        "chunk_size": int(model_cfg.chunk_size),
        "time_window": int(getattr(ds, "time_window", 1)),
        "styles": list(styles),
        "field_stats": _field_stats(ds),
        "collate_s": float(t_collate),
        "commit": git_commit(),
    }

    batch_d = batch.to(dev)
    if trace and is_cuda:
        torch.cuda.memory._record_memory_history(max_entries=200_000, stacks="all")

    oom = None
    for style in styles:
        mask = make_v2_pixel_mask(batch_d, style, model_cfg.mask_frac, gen)
        if is_cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        try:
            mse, loss = v2_recon_loss(model, batch_d, mask, model_cfg, style)
            loss.backward()
        except torch.OutOfMemoryError as exc:
            oom = res["oom"] = {"style": style, "error": str(exc).split(". ")[0]}
            break
        if is_cuda:
            torch.cuda.synchronize(dev)
        res[f"{style}_fwd_bwd_s"] = float(time.perf_counter() - t0)
        res[f"{style}_mse"] = float(mse.item())
        res[f"{style}_loss"] = float(loss.item())
        if is_cuda:
            res[f"{style}_peak_gpu_gb"] = float(
                torch.cuda.max_memory_allocated(dev) / 1e9
            )
        del mse, loss, mask
        model.zero_grad(set_to_none=True)
        if is_cuda:
            torch.cuda.empty_cache()

    res["peak_gpu_gb"] = max(
        (v for k, v in res.items() if k.endswith("_peak_gpu_gb")),
        default=None,
    )

    if trace and is_cuda:
        snap = torch.cuda.memory._snapshot()
        torch.cuda.memory._record_memory_history(enabled=None)
        allocs = [
            e for tr in snap["device_traces"] for e in tr if e["action"] == "alloc"
        ]
        allocs.sort(key=lambda e: e["size"], reverse=True)
        res["largest_allocations"] = [
            {
                "gb": e["size"] / 1e9,
                "where": [
                    f"{Path(f['filename']).name}:{f['line']} {f['name']}"
                    for f in e.get("frames", [])
                    if "visibility_tokenizer" in f["filename"]
                    or "torch/nn/functional" in f["filename"]
                ][:4],
            }
            for e in allocs[:5]
        ]
        if oom is not None:
            ev = [
                e for tr in snap["device_traces"] for e in tr if e["action"] == "oom"
            ]
            oom["requests"] = [
                {
                    "gb": e["size"] / 1e9,
                    "frames": [
                        f"{Path(f['filename']).name}:{f['line']} {f['name']}"
                        for f in e.get("frames", [])
                    ][:25],
                }
                for e in ev[:2]
            ]

    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(res, indent=2) + "\n"
    (out_dir / "check.json").write_text(text)
    print(text, end="", flush=True)
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train V2PixelTransformer or run a single-group GPU gate check."
    )
    ap.add_argument("native_dirs", nargs="+", help="one or more extracted native dirs")
    ap.add_argument("--out", required=True, help="output directory for logs & checkpoints")
    ap.add_argument(
        "--amp-mode",
        choices=list(AMP_MODES),
        default="continuum_ratio",
        help="amplitude feature encoding mode (default: continuum_ratio)",
    )
    ap.add_argument("--chunk-size", type=int, default=128, help="max channels per chunk")
    ap.add_argument("--time-window", type=int, default=5, help="instants per time group")
    ap.add_argument(
        "--val-native-dir",
        nargs="*",
        default=None,
        help="held-out field(s) scored every epoch, never trained on",
    )
    ap.add_argument(
        "--val-middle",
        action="store_true",
        help="validate on deterministic middle-of-scan groups (val_ds.middle_groups())",
    )
    ap.add_argument(
        "--check-one-group",
        action="store_true",
        help="run one forward+backward pass per style, write check.json, and exit",
    )
    ap.add_argument(
        "--trace-memory",
        action="store_true",
        help="with --check-one-group: include top CUDA allocations in check.json",
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--groups-per-batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--patience",
        type=int,
        default=10,
        help="early-stopping patience in epochs (<=0 disables early stopping)",
    )
    ap.add_argument("--min-improve", type=float, default=0.01)
    ap.add_argument(
        "--early-stop-metric",
        choices=list(EARLY_STOP_METRICS),
        default="val_mse",
        help="validation metric used for early stopping (default: val_mse)",
    )
    ap.add_argument(
        "--resume",
        nargs="?",
        const="AUTO",
        default=None,
        help=(
            "resume from a checkpoint (.pt) or run directory; "
            "pass bare --resume to auto-resume from --out if a checkpoint exists"
        ),
    )
    ap.add_argument("--device", default=None, help="device ('cpu', 'cuda:0', or auto)")
    ap.add_argument("--no-nll", action="store_false", dest="nll", default=True)
    ap.add_argument(
        "--no-group-by-chunk",
        action="store_false",
        dest="group_by_chunk",
        default=True,
    )
    ap.add_argument(
        "--no-spw-context", action="store_false", dest="spw_context", default=True
    )
    ap.add_argument("--no-dec-meta", action="store_false", dest="dec_meta", default=True)
    ap.add_argument("--no-meta-rel", action="store_false", dest="meta_rel", default=True)
    ap.add_argument(
        "--no-grad-ckpt", action="store_false", dest="grad_ckpt", default=True
    )
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--ffn-dim", type=int, default=None)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--min-chan-period", type=int, default=8)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ds = V2VisDataset(
        args.native_dirs,
        chunk_size=args.chunk_size,
        time_window=args.time_window,
        group_by_chunk=args.group_by_chunk,
        spw_context=args.spw_context,
        amp_mode=args.amp_mode,
        seed=args.seed,
    )
    val_ds = (
        V2VisDataset(
            args.val_native_dir,
            chunk_size=args.chunk_size,
            time_window=args.time_window,
            group_by_chunk=args.group_by_chunk,
            spw_context=args.spw_context,
            amp_mode=args.amp_mode,
            seed=args.seed,
        )
        if args.val_native_dir
        else None
    )

    ffn_dim = 2 * args.d_model if args.ffn_dim is None else args.ffn_dim
    model_cfg = V2ModelConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=ffn_dim,
        nll=args.nll,
        min_chan_period=args.min_chan_period,
        time_axis=args.time_window > 1,
        meta_rel=args.meta_rel,
        dec_meta=args.dec_meta,
        spw_context=args.spw_context,
        latent_dim=args.latent_dim,
        grad_ckpt=args.grad_ckpt,
        amp_mode=args.amp_mode,
        chunk_size=args.chunk_size,
    )
    patience = args.patience if (args.patience is not None and args.patience > 0) else None
    train_cfg = V2TrainConfig(
        epochs=args.epochs,
        groups_per_batch=args.groups_per_batch,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        patience=patience,
        min_improve=args.min_improve,
        early_stop_metric=args.early_stop_metric,
    )

    if args.check_one_group:
        check_one_group(ds, model_cfg, train_cfg, out_dir, trace=args.trace_memory)
        return

    resume_arg: Path | None = None
    if args.resume is not None:
        if args.resume == "AUTO":
            for cand_name in ("last.pt", "best.pt", "checkpoint.pt"):
                cand = out_dir / cand_name
                if cand.is_file():
                    resume_arg = cand
                    break
        else:
            resume_arg = Path(args.resume)

    val_groups = (
        val_ds.middle_groups() if (val_ds is not None and args.val_middle) else None
    )
    if val_groups is not None:
        print(
            f"validation: {len(val_groups)} of {val_ds.n_groups} groups "
            "(middle of each scan, per chunk)",
            flush=True,
        )

    commit = git_commit()
    extra_meta = {
        "commit": commit,
        "native_dirs": [str(d) for d in args.native_dirs],
        "time_window": int(args.time_window),
        "chunk_size": int(args.chunk_size),
        "amp_mode": args.amp_mode,
    }

    with open(out_dir / "train.log", "a", encoding="utf-8") as log:

        def _epoch_end(ep: int, model: V2PixelTransformer, line: str) -> None:
            log.write(line + "\n")
            log.flush()

        model = train_v2(
            ds,
            model_cfg,
            train_cfg,
            out_dir=out_dir,
            epoch_end=_epoch_end,
            val_ds=val_ds,
            val_groups=val_groups,
            extra_meta=extra_meta,
            resume=resume_arg,
        )

    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"
    if not last_path.exists():
        last_ckpt = {
            "format": "visibility-tokenizer-v2",
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
            **extra_meta,
        }
        torch.save(last_ckpt, last_path)

    if best_path.exists():
        shutil.copyfile(best_path, out_dir / "checkpoint.pt")
        best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
        export_model = V2PixelTransformer(model_cfg)
        export_model.load_state_dict(best_ck["state_dict"], strict=True)
        export_meta = {
            "epoch": best_ck.get("best_epoch"),
            "best_val_mse": best_ck.get("best_val_mse"),
            "time_window": int(args.time_window),
            "chunk_size": int(args.chunk_size),
            "amp_mode": args.amp_mode,
            "commit": commit,
        }
    else:
        shutil.copyfile(last_path, out_dir / "checkpoint.pt")
        export_model = model
        export_meta = {
            "epoch": len(getattr(model, "_history", [])) - 1,
            "time_window": int(args.time_window),
            "chunk_size": int(args.chunk_size),
            "amp_mode": args.amp_mode,
            "commit": commit,
        }

    save_v2_bundle(export_model, model_cfg, out_dir / "bundle", meta=export_meta)

    best_metric = getattr(model, "_best_metric", None)
    (out_dir / "run_args.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "commit": commit,
                "elapsed_seconds": float(time.perf_counter() - t0),
                "n_groups": int(ds.n_groups),
                "field_stats": _field_stats(ds),
                "best_epoch": getattr(model, "_best_epoch", None),
                "best_metric": (
                    float(best_metric)
                    if best_metric is not None and math.isfinite(best_metric)
                    else None
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out_dir / 'checkpoint.pt'} and {out_dir / 'bundle'}", flush=True)


if __name__ == "__main__":
    main()
