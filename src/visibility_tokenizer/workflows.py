"""End-to-end staged workflows composing ``ms/``, ``encoder/``, ``flagger/``,
``baselines/``, ``eval/``, and ``viz/``.

Checkpointed workspace layout (kept by default; opt-in ``clean_work=True``):

    <out_dir>/_work/field{fid}_{name}/
        01_extract/     # Native MS visibility/meta extraction + .done
        02_cluster/     # 200k latent sample + Leiden clusterer + regime + .done
        03_head/        # Per-field 1-antenna 18D MLP head checkpoint + .done
        04_masks/       # Full-MS vistok (+ comparator) spw{dd}_{label}.npy + .done
        05_benchmark/   # Calibration tables, spectra.npz, metrics + .done
        06_rescue/      # Rescued-band survival, B(nu) smoothness, tclean images + .done

Each stage writes an atomic ``.done`` JSON file carrying a SHA-256 fingerprint
of its inputs and expected artifacts so downstream commands (``benchmark``,
``rescue-image``) auto-reuse prior stages with zero hand-typed paths.

All heavy backends (``casatools``, ``aoflagger``, ``torch``, ``matplotlib``)
are imported lazily inside workflow functions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from visibility_tokenizer.contracts import (
    CalibrationResult,
    FieldData,
    FlagAccounting,
    FlaggerConfig,
    ImageStats,
    MaskSet,
    RegimeDecision,
    RescuedReport,
)

STAGE_EXTRACT = "01_extract"
STAGE_CLUSTER = "02_cluster"
STAGE_HEAD = "03_head"
STAGE_MASKS = "04_masks"
STAGE_BENCHMARK = "05_benchmark"
STAGE_RESCUE = "06_rescue"

ALL_STAGES: tuple[str, ...] = (
    STAGE_EXTRACT,
    STAGE_CLUSTER,
    STAGE_HEAD,
    STAGE_MASKS,
    STAGE_BENCHMARK,
    STAGE_RESCUE,
)


def sanitize_field_name(name: str) -> str:
    """Sanitize a Measurement Set field name into a safe directory token."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "field"


def field_work_dir(out_dir: str | Path, field_id: int, field_name: str) -> Path:
    """Return ``<out_dir>/_work/field{fid}_{name}``."""
    return Path(out_dir) / "_work" / f"field{int(field_id)}_{sanitize_field_name(field_name)}"


@dataclass(frozen=True)
class FieldStageDirs:
    """Resolved checkpointed stage directories for one field."""

    root: Path
    extract: Path
    cluster: Path
    head: Path
    masks: Path
    benchmark: Path
    rescue: Path

    @classmethod
    def for_field(cls, out_dir: str | Path, field_id: int, field_name: str) -> FieldStageDirs:
        root = field_work_dir(out_dir, field_id, field_name)
        return cls(
            root=root,
            extract=root / STAGE_EXTRACT,
            cluster=root / STAGE_CLUSTER,
            head=root / STAGE_HEAD,
            masks=root / STAGE_MASKS,
            benchmark=root / STAGE_BENCHMARK,
            rescue=root / STAGE_RESCUE,
        )


def _canonical_json(obj: Any) -> str:
    def _default(x: Any) -> Any:
        if isinstance(x, Path):
            return str(x)
        if hasattr(x, "to_dict"):
            return x.to_dict()
        if isinstance(x, (set, frozenset)):
            return sorted(x)
        raise TypeError(f"Object of type {type(x).__name__} is not JSON serializable")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def stage_fingerprint(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hex digest of a stage's input specification."""
    return hashlib.sha256(_canonical_json(dict(payload)).encode("utf-8")).hexdigest()


def read_stage_done(stage_dir: str | Path) -> dict[str, Any] | None:
    """Read ``<stage_dir>/.done`` if present and valid JSON; else return None."""
    done_path = Path(stage_dir) / ".done"
    if not done_path.is_file():
        return None
    try:
        data = json.loads(done_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def is_stage_done(
    stage_dir: str | Path,
    fingerprint: str,
    *,
    required_files: Sequence[str | Path] = (),
) -> bool:
    """Return True iff ``.done`` matches ``fingerprint`` and all artifacts exist."""
    sdir = Path(stage_dir)
    data = read_stage_done(sdir)
    if data is None or data.get("fingerprint") != fingerprint:
        return False
    for rel in data.get("artifacts", ()):
        p = Path(rel)
        if not p.is_absolute():
            p = sdir / p
        if not p.exists():
            return False
    for req in required_files:
        p = Path(req)
        if not p.is_absolute():
            p = sdir / p
        if not p.exists():
            return False
    return True


def mark_stage_done(
    stage_dir: str | Path,
    fingerprint: str,
    *,
    stage: str,
    artifacts: Sequence[str | Path] = (),
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``<stage_dir>/.done`` via temp-file + ``os.replace``."""
    sdir = Path(stage_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    done_path = sdir / ".done"
    tmp_path = sdir / f".done.tmp.{os.getpid()}.{time.time_ns()}"
    record: dict[str, Any] = {
        "stage": stage,
        "fingerprint": fingerprint,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifacts": [str(a) for a in artifacts],
        "metadata": dict(metadata) if metadata is not None else {},
    }
    tmp_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, done_path)
    return done_path


def git_provenance(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Return ``{'git_commit': str | None, 'git_dirty': bool | None}``."""
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return {"git_commit": commit, "git_dirty": bool(status.strip())}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def build_provenance(
    *,
    bundle: str | Path | None,
    config: FlaggerConfig,
    field_data: FieldData | None = None,
    regime: RegimeDecision | None = None,
    accounting: FlagAccounting | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble full provenance dictionary for ``report.json``."""
    prov = git_provenance()
    prov.update(
        {
            "bundle": None if bundle is None else str(Path(bundle).resolve()),
            "flagger_config": config.to_dict(),
            "chan_extend_frac": config.chan_extend_frac,
            "seed": config.seed,
            "spw_nchan": (
                {str(k): int(v) for k, v in field_data.nchan_per_dd.items()}
                if field_data is not None
                else {}
            ),
            "regime": None if regime is None else regime.to_dict(),
            "flag_accounting": None if accounting is None else accounting.to_dict(),
        }
    )
    if extra:
        prov.update(dict(extra))
    return prov


# ---------------------------------------------------------------------------
# Internal helpers for staged execution
# ---------------------------------------------------------------------------


def _resolve_fields(
    ms_path: str,
    requested_fields: Sequence[int] | None,
    dd_ids: Sequence[int] | None,
) -> list[tuple[int, str]]:
    from visibility_tokenizer.ms import ms_fields

    entries = [e for e in ms_fields(ms_path) if int(e["nrows"]) > 0]
    if dd_ids is not None:
        dd_set = {int(d) for d in dd_ids}
        entries = [e for e in entries if dd_set.intersection(int(d) for d in e["dd_ids"])]
    by_id = {int(e["field_id"]): str(e["field_name"]) for e in entries}

    if requested_fields is not None:
        missing = [int(f) for f in requested_fields if int(f) not in by_id]
        if missing:
            raise ValueError(
                f"Requested FIELD_ID(s) {missing} have no cross-correlation rows in {ms_path} "
                f"(present: {sorted(by_id)})"
            )
        return [(int(f), by_id[int(f)]) for f in requested_fields]

    if not by_id:
        raise ValueError(f"No cross-correlation rows found in {ms_path}")
    return [(fid, by_id[fid]) for fid in sorted(by_id)]


def _resolve_device(device: str) -> str:
    import torch

    from visibility_tokenizer.encoder import pick_device

    if device == "auto":
        return str(pick_device(None)) if torch.cuda.is_available() else "cpu"
    return str(pick_device(device))


def _infer_aoflagger_strategy(telescope: str, field_data: FieldData, ms_path: str) -> str:
    req = str(telescope).strip()
    if req.lower() != "auto":
        return req
    ants_lower = [a.lower() for a in field_data.ant_names]
    ms_lower = Path(ms_path).name.lower()
    if any(a.startswith("ea") for a in ants_lower) or "vla" in ms_lower:
        return "vla-default"
    if any(a.startswith("m0") for a in ants_lower) or "meerkat" in ms_lower:
        return "meerkat-default"
    return "generic-default"


def _pick_representative_baseline(field_data: FieldData, regime: RegimeDecision | None) -> tuple[int, int]:
    """Pick a representative (ant1, ant2) pair present in the extracted native data."""
    first_dd = field_data.dd_ids[0]
    with np.load(field_data.native_path / f"spw{first_dd}_meta.npz") as m:
        a1 = np.asarray(m["ant1"], dtype=np.int64)
        a2 = np.asarray(m["ant2"], dtype=np.int64)
    if regime is not None and regime.ref_ant is not None:
        ra = int(regime.ref_ant)
        sel = np.flatnonzero((a1 == ra) | (a2 == ra))
        if sel.size > 0:
            i = int(sel[0])
            return int(a1[i]), int(a2[i])
    if a1.size > 0:
        return int(a1[0]), int(a2[0])
    return 0, 1


def _ensure_stage_extract(
    ms_path: str,
    field_id: int,
    dirs: FieldStageDirs,
    *,
    data_column: str = "DATA",
    dd_ids: Sequence[int] | None = None,
) -> FieldData:
    from visibility_tokenizer.ms import extract_field_native

    fp = stage_fingerprint(
        {
            "stage": STAGE_EXTRACT,
            "ms": str(Path(ms_path).resolve()),
            "field": int(field_id),
            "data_column": data_column,
            "dd_ids": None if dd_ids is None else [int(d) for d in dd_ids],
        }
    )
    fd_json = dirs.extract / "field_data.json"
    if is_stage_done(dirs.extract, fp, required_files=[fd_json]):
        return FieldData.read_json(fd_json)

    fd = extract_field_native(
        ms_path,
        dirs.extract,
        field=field_id,
        data_column=data_column,
        dd_ids=dd_ids,
    )
    artifacts = ["field_data.json"] + [
        f"spw{d}_vis.npy" for d in fd.dd_ids
    ] + [f"spw{d}_meta.npz" for d in fd.dd_ids]
    mark_stage_done(dirs.extract, fp, stage=STAGE_EXTRACT, artifacts=artifacts)
    return fd


def _ensure_vistok_stages(
    field_data: FieldData,
    dirs: FieldStageDirs,
    *,
    model_dir: str | Path | None,
    config: FlaggerConfig,
    device: str,
) -> tuple[MaskSet, RegimeDecision, dict[str, Any]]:
    """Run or reuse stages 02_cluster -> 03_head -> 04_masks for one field."""
    # Check if 04_masks is already cached when model_dir is omitted (e.g. benchmark/rescue-image)
    mask_json = dirs.masks / "mask_set_vistok.json"
    regime_json = dirs.head / "regime.json"
    if model_dir is None:
        if mask_json.is_file() and regime_json.is_file():
            ms_obj = MaskSet.read_json(mask_json)
            reg_obj = RegimeDecision.read_json(regime_json)
            head_sum_path = dirs.head / "head_summary.json"
            head_sum = (
                json.loads(head_sum_path.read_text(encoding="utf-8"))
                if head_sum_path.is_file()
                else {}
            )
            return ms_obj, reg_obj, head_sum
        raise ValueError(
            f"--model is required because cached vistok masks were not found at {mask_json}"
        )

    from visibility_tokenizer.encoder import V2VisDataset, load_bundle
    from visibility_tokenizer.flagger import (
        detect_regime,
        fit_leiden_clusterer,
        load_clusterer,
        load_label_head,
        load_sample,
        sample_latents,
        save_clusterer,
        save_sample,
        train_perfield_1ant_head,
        write_head_masks,
    )

    bundle_resolved = str(Path(model_dir).resolve())
    dev = _resolve_device(device)
    model = None
    model_cfg = None
    model_meta: dict[str, Any] = {}

    def _get_model():
        nonlocal model, model_cfg, model_meta
        if model is None:
            model, model_cfg, model_meta = load_bundle(bundle_resolved, device=dev)
        return model, model_cfg, model_meta

    # ---- Stage 02: sample + Leiden cluster + regime ----
    fp_cluster = stage_fingerprint(
        {
            "stage": STAGE_CLUSTER,
            "native_dir": str(field_data.native_path.resolve()),
            "bundle": bundle_resolved,
            "sample_size": config.sample_size,
            "pca_dims": config.pca_dims,
            "knn": config.knn,
            "resolution": config.resolution,
            "phase_cos_floor": config.phase_cos_floor,
            "role": config.role,
            "seed": config.seed,
        }
    )
    sample_npz = dirs.cluster / "sample_latent.npz"
    clust_npz = dirs.cluster / "clusterer.npz"
    clust_regime_json = dirs.cluster / "regime.json"

    if is_stage_done(
        dirs.cluster, fp_cluster, required_files=[sample_npz, clust_npz, clust_regime_json]
    ):
        sample = None
        clusterer = None
        regime = RegimeDecision.read_json(clust_regime_json)
    else:
        t0 = time.perf_counter()
        dirs.cluster.mkdir(parents=True, exist_ok=True)
        mdl, mcfg, mmeta = _get_model()
        eff_tw = int(mmeta.get("time_window", 5)) if mcfg.time_axis else 1
        ds = V2VisDataset(
            field_data.native_path,
            chunk_size=int(mcfg.chunk_size),
            time_window=eff_tw,
            group_by_chunk=True,
            spw_context=bool(mcfg.spw_context),
            amp_mode=str(mcfg.amp_mode),
            seed=config.seed,
        )
        sample = sample_latents(
            mdl,
            ds,
            n_samples=config.sample_size,
            seed=config.seed,
            device=dev,
            native_dir=field_data.native_path,
        )
        save_sample(sample, sample_npz)
        clusterer = fit_leiden_clusterer(
            sample,
            pca_dims=config.pca_dims,
            knn=config.knn,
            resolution=config.resolution,
            seed=config.seed,
        )
        save_clusterer(clusterer, clust_npz)
        regime = detect_regime(
            sample,
            clusterer,
            phase_cos_floor=config.phase_cos_floor,
            ant_names=field_data.ant_names,
            role=config.role,
        )
        regime.write_json(clust_regime_json)
        mark_stage_done(
            dirs.cluster,
            fp_cluster,
            stage=STAGE_CLUSTER,
            artifacts=["sample_latent.npz", "clusterer.npz", "regime.json"],
            metadata={"seconds": time.perf_counter() - t0},
        )

    # ---- Stage 03: per-field 1-antenna 18D MLP head ----
    fp_head = stage_fingerprint(
        {
            "stage": STAGE_HEAD,
            "cluster_fp": fp_cluster,
            "hidden_dim": config.hidden_dim,
            "phase_cos_floor": config.phase_cos_floor,
            "seed": config.seed,
            # only part of the key when non-default, so existing ref_ant caches stay valid
            **({"head_scope": config.head_scope} if config.head_scope != "ref_ant" else {}),
        }
    )
    head_pt = dirs.head / "head.pt"
    head_sum_json = dirs.head / "head_summary.json"
    head_regime_json = dirs.head / "regime.json"

    if is_stage_done(
        dirs.head, fp_head, required_files=[head_pt, head_sum_json, head_regime_json]
    ):
        head = None
        head_summary = json.loads(head_sum_json.read_text(encoding="utf-8"))
        regime = RegimeDecision.read_json(head_regime_json)
    else:
        t0 = time.perf_counter()
        dirs.head.mkdir(parents=True, exist_ok=True)
        if sample is None:
            sample = load_sample(sample_npz)
        if clusterer is None:
            clusterer = load_clusterer(clust_npz)
        head, head_summary, regime = train_perfield_1ant_head(
            sample,
            clusterer,
            dirs.head,
            config=config,
            regime=regime,
            device=dev,
            ant_names=field_data.ant_names,
        )
        regime.write_json(head_regime_json)
        head_sum_json.write_text(json.dumps(head_summary, indent=2) + "\n", encoding="utf-8")
        mark_stage_done(
            dirs.head,
            fp_head,
            stage=STAGE_HEAD,
            artifacts=["head.pt", "head_summary.json", "regime.json"],
            metadata={"seconds": time.perf_counter() - t0},
        )

    # ---- Stage 04: full-MS streaming prediction + ext75 ----
    fp_masks = stage_fingerprint(
        {
            "stage": STAGE_MASKS,
            "head_fp": fp_head,
            "chan_extend_frac": config.chan_extend_frac,
        }
    )
    if is_stage_done(dirs.masks, fp_masks, required_files=[mask_json]):
        mask_set = MaskSet.read_json(mask_json)
    else:
        t0 = time.perf_counter()
        dirs.masks.mkdir(parents=True, exist_ok=True)
        mdl, mcfg, mmeta = _get_model()
        eff_tw = int(mmeta.get("time_window", 5)) if mcfg.time_axis else 1
        if head is None:
            head = load_label_head(head_pt, device=dev)
        mask_set = write_head_masks(
            mdl,
            head,
            field_data.native_path,
            dirs.masks,
            chunk_size=int(mcfg.chunk_size),
            time_window=eff_tw,
            device=dev,
            chan_extend_frac=config.chan_extend_frac,
            mask_label="vistok",
        )
        mask_set.write_json(mask_json)
        artifacts = ["mask_set_vistok.json"] + [
            f"spw{d}_vistok.npy" for d in field_data.dd_ids
        ]
        mark_stage_done(
            dirs.masks,
            fp_masks,
            stage=STAGE_MASKS,
            artifacts=artifacts,
            metadata={"seconds": time.perf_counter() - t0},
        )

    return mask_set, regime, head_summary


def _render_flag_diagnostics(
    field_data: FieldData,
    mask_set: MaskSet,
    regime: RegimeDecision,
    plots_dir: Path,
) -> list[str]:
    from visibility_tokenizer.viz import plot_baseline_mask_comparison

    plots_dir.mkdir(parents=True, exist_ok=True)
    a1, a2 = _pick_representative_baseline(field_data, regime)
    pol_lbl = field_data.corr_names[0] if field_data.corr_names else "pol0"
    out_png, _ = plot_baseline_mask_comparison(
        field_data.native_path,
        [("none", None, None), ("vistok", mask_set.mask_path, "vistok")],
        ant1=a1,
        ant2=a2,
        out_path=plots_dir / f"baseline_waterfall_{pol_lbl}.png",
        pol=0,
        ant_names=field_data.ant_names,
        title=f"{field_data.field_name} (field {field_data.field_id}): raw vs vistok",
        tag="vistok flag",
    )
    return [str(out_png)]


# ---------------------------------------------------------------------------
# Public Workflows
# ---------------------------------------------------------------------------


def run_flag_workflow(
    ms: str | Path,
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    config: FlaggerConfig | None = None,
    action: str = "apply",
    fields: Sequence[int] | None = None,
    dd_ids: Sequence[int] | None = None,
    data_column: str = "DATA",
    device: str = "auto",
    clear_first: bool = False,
    flagbackup: bool = True,
    allow_prefix: str | Path | None = None,
    clean_work: bool = False,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Run the end-to-end v3 flagging workflow on a Measurement Set."""
    from visibility_tokenizer.ms import (
        apply_mask_to_ms,
        check_scratch_path,
        compute_flag_accounting,
        save_ms_flagbackup,
    )

    if action not in ("apply", "calculate"):
        raise ValueError(f"action must be 'apply' or 'calculate', got {action!r}")

    cfg = config if config is not None else FlaggerConfig()
    ms_resolved = (
        check_scratch_path(ms, allow_prefix)
        if action == "apply"
        else str(Path(ms).resolve())
    )
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_root = out_root / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    target_fields = _resolve_fields(ms_resolved, fields, dd_ids)
    backup_version: str | None = None
    if action == "apply" and flagbackup:
        backup_version = save_ms_flagbackup(ms_resolved, allow_prefix=allow_prefix)

    field_reports: list[dict[str, Any]] = []
    try:
        for fid, fname in target_fields:
            dirs = FieldStageDirs.for_field(out_root, fid, fname)
            field_data = _ensure_stage_extract(
                ms_resolved, fid, dirs, data_column=data_column, dd_ids=dd_ids
            )
            mask_set, regime, head_summary = _ensure_vistok_stages(
                field_data,
                dirs,
                model_dir=model_dir,
                config=cfg,
                device=device,
            )

            ms_accounting: FlagAccounting | None = None
            if action == "apply":
                apply_mask_to_ms(
                    ms_resolved,
                    mask_set.mask_path,
                    dd_ids=field_data.dd_ids,
                    field=fid,
                    native_dir=field_data.native_path,
                    allow_prefix=allow_prefix,
                    pattern="spw{dd}_vistok.npy",
                    clear_first=clear_first,
                )
                ms_accounting = compute_flag_accounting(
                    ms_resolved, fid, field_data.dd_ids, label="vistok"
                )

            final_acc = ms_accounting if ms_accounting is not None else mask_set.accounting
            f_out = out_root if len(target_fields) == 1 else (out_root / dirs.root.name)
            plots = (
                _render_flag_diagnostics(field_data, mask_set, regime, f_out / "plots")
                if make_plots
                else []
            )

            prov = build_provenance(
                bundle=model_dir,
                config=cfg,
                field_data=field_data,
                regime=regime,
                accounting=final_acc,
                extra={"head_summary": head_summary},
            )
            field_reports.append(
                {
                    "field_id": int(fid),
                    "field_name": fname,
                    "work_dir": str(dirs.root),
                    "field_data": field_data.to_dict(),
                    "regime": regime.to_dict(),
                    "mask_set": mask_set.to_dict(),
                    "flag_accounting": None if final_acc is None else final_acc.to_dict(),
                    "plots": plots,
                    "provenance": prov,
                }
            )
    finally:
        if clean_work and work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    report: dict[str, Any] = {
        "command": "flag",
        "ms": ms_resolved,
        "action": action,
        "backup_version": backup_version,
        "provenance": build_provenance(bundle=model_dir, config=cfg),
        "fields": field_reports,
    }
    (out_root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_benchmark_workflow(
    ms: str | Path,
    out_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    config: FlaggerConfig | None = None,
    comparators: Sequence[str] = ("none", "tfcrop", "rflag", "aoflagger", "vistok"),
    fields: Sequence[int] | None = None,
    dd_ids: Sequence[int] | None = None,
    data_column: str = "DATA",
    device: str = "auto",
    telescope: str = "auto",
    tfcrop_cutoff: float = 4.0,
    applymode: str = "calflagstrict",
    combine_spw_gain: bool = False,
    edge_trim_frac: float = 0.05,
    run_imaging: bool = False,
    target_type: str = "calibrator",
    niter: int | None = None,
    allow_prefix: str | Path | None = None,
    clean_work: bool = False,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Run comparator flaggers + calibration (+ optional continuum imaging) on an MS.

    Auto-reuses ``01_extract .. 04_masks`` from ``<out_dir>/_work/`` when present.
    """
    from visibility_tokenizer.baselines import run_aoflagger, run_rflag, run_tfcrop
    from visibility_tokenizer.eval import calibrate_masks, run_tclean_image
    from visibility_tokenizer.ms import (
        apply_mask_to_ms,
        check_scratch_path,
        save_ms_flagbackup,
    )
    from visibility_tokenizer.viz import (
        compute_spw_edge_mask,
        plot_baseline_mask_comparison,
        plot_calibrated_spectrum,
        plot_continuum_comparison,
        plot_per_antenna_spectra,
    )

    cfg = config if config is not None else FlaggerConfig()
    ms_resolved = check_scratch_path(ms, allow_prefix)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_root = out_root / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    target_fields = _resolve_fields(ms_resolved, fields, dd_ids)
    backup_version = save_ms_flagbackup(ms_resolved, allow_prefix=allow_prefix)

    field_reports: list[dict[str, Any]] = []
    try:
        for fid, fname in target_fields:
            dirs = FieldStageDirs.for_field(out_root, fid, fname)
            field_data = _ensure_stage_extract(
                ms_resolved, fid, dirs, data_column=data_column, dd_ids=dd_ids
            )

            regime: RegimeDecision | None = None
            mask_specs: dict[str, Any] = {}
            mask_dirs_for_wf: list[tuple[str, str | Path | None, str | None]] = []

            if "vistok" in comparators:
                v_mask, regime, _ = _ensure_vistok_stages(
                    field_data, dirs, model_dir=model_dir, config=cfg, device=device
                )
                mask_specs["vistok"] = v_mask
            elif (dirs.head / "regime.json").is_file():
                regime = RegimeDecision.read_json(dirs.head / "regime.json")

            refant = (
                regime.ref_ant_name
                if (regime is not None and regime.ref_ant_name)
                else (field_data.ant_names[0] if field_data.ant_names else "0")
            )

            dirs.masks.mkdir(parents=True, exist_ok=True)
            for comp in comparators:
                if comp == "none":
                    mask_specs["none"] = "none"
                    mask_dirs_for_wf.append(("none", None, None))
                elif comp == "vistok":
                    mask_dirs_for_wf.append(("vistok", dirs.masks, "vistok"))
                elif comp == "tfcrop":
                    tf_json = dirs.masks / "mask_set_tfcrop.json"
                    if tf_json.is_file():
                        tf_ms = MaskSet.read_json(tf_json)
                    else:
                        tf_ms = run_tfcrop(
                            ms_resolved,
                            fid,
                            dirs.masks,
                            dd_ids=field_data.dd_ids,
                            cutoff=tfcrop_cutoff,
                            allow_prefix=allow_prefix,
                        )
                        tf_ms.write_json(tf_json)
                    mask_specs["tfcrop"] = "tfcrop"
                    mask_dirs_for_wf.append(("tfcrop", dirs.masks, "tfcrop"))
                elif comp == "rflag":
                    rf_json = dirs.masks / "mask_set_rflag.json"
                    if rf_json.is_file():
                        rf_ms = MaskSet.read_json(rf_json)
                    else:
                        rf_ms = run_rflag(
                            ms_resolved,
                            fid,
                            dirs.masks,
                            refant=refant,
                            dd_ids=field_data.dd_ids,
                            tfcrop_cutoff=tfcrop_cutoff,
                            applymode=applymode,
                            combine_spw_gain=combine_spw_gain,
                            allow_prefix=allow_prefix,
                            cal_work_dir=dirs.benchmark / "rflag_pre_cal",
                        )
                        rf_ms.write_json(rf_json)
                    mask_specs["rflag"] = "rflag"
                    mask_dirs_for_wf.append(("rflag", dirs.masks, "rflag"))
                elif comp == "aoflagger":
                    strat = _infer_aoflagger_strategy(telescope, field_data, ms_resolved)
                    ao_json = dirs.masks / "mask_set_aoflagger.json"
                    if ao_json.is_file():
                        ao_ms = MaskSet.read_json(ao_json)
                    else:
                        ao_ms = run_aoflagger(
                            field_data,
                            dirs.masks,
                            field=fid,
                            dd_ids=field_data.dd_ids,
                            strategy=strat,
                            label="aoflagger",
                            data_column=data_column,
                        )
                        ao_ms.write_json(ao_json)
                    mask_specs["aoflagger"] = ao_ms
                    mask_dirs_for_wf.append(("aoflagger", dirs.masks, "aoflagger"))
                else:
                    raise ValueError(f"Unknown comparator {comp!r}")

            # ---- Stage 05: calibration benchmark ----
            dirs.benchmark.mkdir(parents=True, exist_ok=True)
            trim_edge = max(
                1,
                int(
                    round(
                        edge_trim_frac
                        * min(field_data.nchan_per_dd.values(), default=64)
                    )
                ),
            )
            cal_results: dict[str, CalibrationResult]
            cal_results, spectra_npz = calibrate_masks(
                ms_resolved,
                fid,
                mask_specs,
                refant=refant,
                out_dir=dirs.benchmark,
                dd_ids=field_data.dd_ids,
                native_dir=field_data.native_path,
                applymode=applymode,
                combine_spw_gain=combine_spw_gain,
                tfcrop_cutoff=tfcrop_cutoff,
                trim_edge=trim_edge,
                allow_prefix=allow_prefix,
            )

            img_stats: dict[str, ImageStats] = {}
            img_maps: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
            if run_imaging:
                from casatasks import applycal

                for comp in comparators:
                    cres = cal_results.get(comp)
                    if cres is None or not cres.ok:
                        img_stats[comp] = ImageStats(
                            label=comp, ok=False, error="calibration_failed"
                        )
                        img_maps[comp] = None
                        continue
                    kt = dirs.benchmark / f"delay_{comp}.K"
                    bt = dirs.benchmark / f"bandpass_{comp}.B"
                    gt = dirs.benchmark / f"gain_{comp}.G"
                    if not (kt.exists() and bt.exists() and gt.exists()):
                        img_stats[comp] = ImageStats(
                            label=comp, ok=False, error="missing_cal_tables"
                        )
                        img_maps[comp] = None
                        continue
                    if comp in ("vistok", "aoflagger", "tfcrop", "rflag"):
                        apply_mask_to_ms(
                            ms_resolved,
                            dirs.masks,
                            dd_ids=field_data.dd_ids,
                            field=fid,
                            native_dir=field_data.native_path,
                            allow_prefix=allow_prefix,
                            pattern=f"spw{{dd}}_{comp}.npy",
                            clear_first=True,
                        )
                    applycal(
                        vis=ms_resolved,
                        field=str(fid),
                        gaintable=[str(kt), str(bt), str(gt)],
                        applymode=applymode,
                        flagbackup=False,
                    )
                    st, pair = run_tclean_image(
                        ms_resolved,
                        fid,
                        dirs.benchmark / f"img_{comp}",
                        dd_ids=field_data.dd_ids,
                        label=comp,
                        target_type=target_type,
                        niter=niter,
                        allow_prefix=allow_prefix,
                    )
                    img_stats[comp] = st
                    img_maps[comp] = pair

            fp_bench = stage_fingerprint(
                {
                    "stage": STAGE_BENCHMARK,
                    "ms": ms_resolved,
                    "field": fid,
                    "comparators": list(comparators),
                    "applymode": applymode,
                    "tfcrop_cutoff": tfcrop_cutoff,
                }
            )
            mark_stage_done(
                dirs.benchmark,
                fp_bench,
                stage=STAGE_BENCHMARK,
                artifacts=["spectra.npz"],
            )

            plots: list[str] = []
            if make_plots:
                f_out = out_root if len(target_fields) == 1 else (out_root / dirs.root.name)
                pdir = f_out / "plots"
                pdir.mkdir(parents=True, exist_ok=True)
                with np.load(spectra_npz, allow_pickle=False) as z:
                    freq = np.asarray(z["freq"], dtype=np.float64)
                    model_arr = np.asarray(z["model"], dtype=np.float64) if "model" in z.files else None
                    spw_nchan = np.asarray(z["spw_nchan"], dtype=np.int64)
                    ant_names = [str(x) for x in z["antenna_names"]]
                    curves = {c: np.asarray(z[c], dtype=np.float64) for c in comparators if c in z.files}
                    per_ant = {
                        c: {
                            a: np.asarray(z[f"{c}_ant_{a}"], dtype=np.float64)
                            for a in ant_names
                            if f"{c}_ant_{a}" in z.files
                        }
                        for c in comparators
                        if c in z.files
                    }
                pre_ff = {
                    c: (cal_results[c].pre_cal.parallel_hand_pct / 100.0)
                    for c in comparators
                    if c in cal_results and cal_results[c].pre_cal is not None
                }
                post_ff = {
                    c: (cal_results[c].post_cal.parallel_hand_pct / 100.0)
                    for c in comparators
                    if c in cal_results and cal_results[c].post_cal is not None
                }
                edge = compute_spw_edge_mask(spw_nchan.tolist(), edge_trim_frac=edge_trim_frac)
                if curves:
                    p_spec = plot_calibrated_spectrum(
                        pdir / "calibrated_spectrum.png",
                        freq,
                        curves,
                        pre_ff,
                        post_ff,
                        model=model_arr,
                        edge_mask=edge,
                        title=f"{Path(ms_resolved).name} ({fname}, field {fid}): calibrated spectrum",
                        tag="vistok benchmark",
                    )
                    plots.append(str(p_spec))
                    p_ant = plot_per_antenna_spectra(
                        pdir / "per_antenna_spectra.png",
                        freq,
                        ant_names,
                        per_ant,
                        pre_ff,
                        edge_mask=edge,
                        title=f"{Path(ms_resolved).name} ({fname}, field {fid}): per-antenna spectra",
                        tag="vistok benchmark",
                    )
                    plots.append(str(p_ant))
                a1, a2 = _pick_representative_baseline(field_data, regime)
                p_wf, _ = plot_baseline_mask_comparison(
                    field_data.native_path,
                    mask_dirs_for_wf,
                    ant1=a1,
                    ant2=a2,
                    out_path=pdir / "baseline_mask_comparison.png",
                    ant_names=field_data.ant_names,
                    title=f"{Path(ms_resolved).name} ({fname}, field {fid}): raw DATA by mask",
                    tag="vistok benchmark",
                )
                plots.append(str(p_wf))
                if run_imaging and img_stats:
                    p_img = plot_continuum_comparison(
                        pdir / "continuum_comparison.png",
                        img_maps,
                        img_stats,
                        labels=list(comparators),
                        pre_flag_pct={k: v * 100.0 for k, v in pre_ff.items()},
                        post_flag_pct={k: v * 100.0 for k, v in post_ff.items()},
                        title=f"{Path(ms_resolved).name} ({fname}, field {fid}): continuum imaging",
                        tag="vistok benchmark",
                    )
                    plots.append(str(p_img))

            field_reports.append(
                {
                    "field_id": int(fid),
                    "field_name": fname,
                    "work_dir": str(dirs.root),
                    "refant": refant,
                    "regime": None if regime is None else regime.to_dict(),
                    "calibration": {k: v.to_dict() for k, v in cal_results.items()},
                    "imaging": {k: v.to_dict() for k, v in img_stats.items()},
                    "plots": plots,
                    "provenance": build_provenance(
                        bundle=model_dir,
                        config=cfg,
                        field_data=field_data,
                        regime=regime,
                    ),
                }
            )
    finally:
        if clean_work and work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    report = {
        "command": "benchmark",
        "ms": ms_resolved,
        "comparators": list(comparators),
        "backup_version": backup_version,
        "provenance": build_provenance(bundle=model_dir, config=cfg),
        "fields": field_reports,
    }
    (out_root / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_rescue_image_workflow(
    ms: str | Path,
    out_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    config: FlaggerConfig | None = None,
    comparator: str = "rflag",
    fields: Sequence[int] | None = None,
    dd_ids: Sequence[int] | None = None,
    data_column: str = "DATA",
    device: str = "auto",
    telescope: str = "auto",
    target_type: str = "calibrator",
    weighting: str = "briggs",
    robust: float = 0.5,
    niter: int | None = None,
    imsize: int | None = None,
    cell_arcsec: float | None = None,
    chan_flag_thresh: float = 0.90,
    vistok_keep_thresh: float = 0.50,
    keep_images: bool = False,
    allow_prefix: str | Path | None = None,
    clean_work: bool = False,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Run rescued-band calibration survival, ``B(nu)`` smoothness, and ``tclean`` imaging.

    Auto-reuses ``_work/`` stages (extract, vistok masks, comparator masks, and
    vistok calibration tables) from prior ``vistok flag`` / ``vistok benchmark`` runs.
    """
    del keep_images

    from casatasks import applycal

    from visibility_tokenizer.baselines import run_aoflagger, run_rflag, run_tfcrop
    from visibility_tokenizer.eval import calibrate_masks, evaluate_rescued_band
    from visibility_tokenizer.ms import (
        apply_mask_to_ms,
        check_scratch_path,
        save_ms_flagbackup,
    )
    from visibility_tokenizer.viz import plot_rescued_band_comparison

    cfg = config if config is not None else FlaggerConfig()
    ms_resolved = check_scratch_path(ms, allow_prefix)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_root = out_root / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    target_fields = _resolve_fields(ms_resolved, fields, dd_ids)
    backup_version = save_ms_flagbackup(ms_resolved, allow_prefix=allow_prefix)

    field_reports: list[dict[str, Any]] = []
    try:
        for fid, fname in target_fields:
            dirs = FieldStageDirs.for_field(out_root, fid, fname)
            field_data = _ensure_stage_extract(
                ms_resolved, fid, dirs, data_column=data_column, dd_ids=dd_ids
            )
            v_mask, regime, _ = _ensure_vistok_stages(
                field_data, dirs, model_dir=model_dir, config=cfg, device=device
            )
            refant = (
                regime.ref_ant_name
                if regime.ref_ant_name
                else (field_data.ant_names[0] if field_data.ant_names else "0")
            )

            # Ensure comparator mask exists in 04_masks
            comp_json = dirs.masks / f"mask_set_{comparator}.json"
            if comp_json.is_file():
                comp_mask = MaskSet.read_json(comp_json)
            elif comparator == "rflag":
                comp_mask = run_rflag(
                    ms_resolved,
                    fid,
                    dirs.masks,
                    refant=refant,
                    dd_ids=field_data.dd_ids,
                    allow_prefix=allow_prefix,
                    cal_work_dir=dirs.benchmark / "rflag_pre_cal",
                )
                comp_mask.write_json(comp_json)
            elif comparator == "tfcrop":
                comp_mask = run_tfcrop(
                    ms_resolved,
                    fid,
                    dirs.masks,
                    dd_ids=field_data.dd_ids,
                    allow_prefix=allow_prefix,
                )
                comp_mask.write_json(comp_json)
            elif comparator == "aoflagger":
                strat = _infer_aoflagger_strategy(telescope, field_data, ms_resolved)
                comp_mask = run_aoflagger(
                    field_data,
                    dirs.masks,
                    field=fid,
                    dd_ids=field_data.dd_ids,
                    strategy=strat,
                    label="aoflagger",
                    data_column=data_column,
                )
                comp_mask.write_json(comp_json)
            else:
                raise ValueError(f"Unsupported comparator for rescue-image: {comparator!r}")

            # Find (or solve) K/B/G for the comparator and for vistok. Reuse the
            # benchmark tables when present; otherwise solve into 06_rescue/cal so
            # the benchmark's spectra.npz is never overwritten.
            dirs.rescue.mkdir(parents=True, exist_ok=True)
            rescue_cal_dir = dirs.rescue / "cal"

            def _tables(d: Path, label: str) -> tuple[Path, Path, Path]:
                return (
                    d / f"delay_{label}.K",
                    d / f"bandpass_{label}.B",
                    d / f"gain_{label}.G",
                )

            def _ensure_tables(label: str, mask: MaskSet) -> tuple[Path, Path, Path]:
                for d in (dirs.benchmark, rescue_cal_dir):
                    tabs = _tables(d, label)
                    if all(p.exists() for p in tabs):
                        return tabs
                calibrate_masks(
                    ms_resolved,
                    fid,
                    {label: mask},
                    refant=refant,
                    out_dir=rescue_cal_dir,
                    dd_ids=field_data.dd_ids,
                    native_dir=field_data.native_path,
                    allow_prefix=allow_prefix,
                )
                tabs = _tables(rescue_cal_dir, label)
                if not all(p.exists() for p in tabs):
                    raise RuntimeError(
                        f"{label} calibration produced no K/B/G tables in {rescue_cal_dir}"
                    )
                return tabs

            comp_tabs = _ensure_tables(comparator, comp_mask)
            kt, bt, gt = _ensure_tables("vistok", v_mask)

            # Leave the MS in the vistok post-cal state that evaluate_rescued_band expects.
            apply_mask_to_ms(
                ms_resolved,
                v_mask.mask_path,
                dd_ids=field_data.dd_ids,
                field=fid,
                native_dir=field_data.native_path,
                allow_prefix=allow_prefix,
                pattern="spw{dd}_vistok.npy",
                clear_first=True,
            )
            applycal(
                vis=ms_resolved,
                field=str(fid),
                gaintable=[str(kt), str(bt), str(gt)],
                applymode="calflagstrict",
                flagbackup=False,
            )

            rescued: RescuedReport = evaluate_rescued_band(
                ms_resolved,
                fid,
                v_mask,
                comp_mask,
                comparator_label=comparator,
                dataset=Path(ms_resolved).name,
                field_name=fname,
                dd_ids=field_data.dd_ids,
                bp_table=bt if bt.exists() else None,
                out_dir=dirs.rescue,
                run_imaging=True,
                target_type=target_type,
                niter=niter,
                weighting=weighting,
                robust=robust,
                imsize=imsize,
                cell_arcsec=cell_arcsec,
                comp_flag_thresh=chan_flag_thresh,
                vistok_keep_thresh=vistok_keep_thresh,
                vistok_caltables=(kt, bt, gt),
                comparator_caltables=comp_tabs,
                allow_prefix=allow_prefix,
            )

            fp_rescue = stage_fingerprint(
                {
                    "stage": STAGE_RESCUE,
                    "ms": ms_resolved,
                    "field": fid,
                    "comparator": comparator,
                    "weighting": weighting,
                    "robust": robust,
                    "niter": niter,
                }
            )
            mark_stage_done(
                dirs.rescue,
                fp_rescue,
                stage=STAGE_RESCUE,
                artifacts=[f"rescued_report_{comparator}.json"],
            )

            plots: list[str] = []
            npz_path = dirs.rescue / f"rescued_images_{comparator}.npz"
            if make_plots and npz_path.is_file():
                f_out = out_root if len(target_fields) == 1 else (out_root / dirs.root.name)
                pdir = f_out / "plots"
                pdir.mkdir(parents=True, exist_ok=True)
                with np.load(npz_path, allow_pickle=False) as z:
                    maps_dict: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
                    for panel_key, npz_prefix in (
                        ("shared_clean", "shared_clean"),
                        ("rescued_only", "rescued_only"),
                        ("vistok_full", "vistok_full"),
                        ("comparator_full", f"{comparator}_full"),
                    ):
                        ki, kr = f"{npz_prefix}_image", f"{npz_prefix}_residual"
                        maps_dict[panel_key] = (
                            (np.asarray(z[ki]), np.asarray(z[kr]))
                            if (ki in z.files and kr in z.files)
                            else None
                        )
                p_res = plot_rescued_band_comparison(
                    pdir / f"rescued_band_{comparator}.png",
                    rescued,
                    maps_dict,
                    tag="vistok rescue-image",
                )
                plots.append(str(p_res))

            field_reports.append(
                {
                    "field_id": int(fid),
                    "field_name": fname,
                    "work_dir": str(dirs.root),
                    "rescued_report": rescued.to_dict(),
                    "plots": plots,
                    "provenance": build_provenance(
                        bundle=model_dir,
                        config=cfg,
                        field_data=field_data,
                        regime=regime,
                    ),
                }
            )
    finally:
        if clean_work and work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    report = {
        "command": "rescue-image",
        "ms": ms_resolved,
        "comparator": comparator,
        "backup_version": backup_version,
        "provenance": build_provenance(bundle=model_dir, config=cfg),
        "fields": field_reports,
    }
    (out_root / "rescue_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


__all__ = [
    "ALL_STAGES",
    "STAGE_BENCHMARK",
    "STAGE_CLUSTER",
    "STAGE_EXTRACT",
    "STAGE_HEAD",
    "STAGE_MASKS",
    "STAGE_RESCUE",
    "FieldStageDirs",
    "build_provenance",
    "field_work_dir",
    "git_provenance",
    "is_stage_done",
    "mark_stage_done",
    "read_stage_done",
    "run_benchmark_workflow",
    "run_flag_workflow",
    "run_rescue_image_workflow",
    "sanitize_field_name",
    "stage_fingerprint",
]
