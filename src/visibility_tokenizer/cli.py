"""Single unified ``vistok`` CLI for visibility-tokenizer v3.

Subcommands:
  - ``vistok flag``: Extract, cluster, detect regime, train 1-ant 18D head,
    predict masks (+ ext75), optionally apply to MS, and render diagnostics.
  - ``vistok benchmark``: Run & calibrate comparator flaggers (``none``,
    ``tfcrop``, ``rflag``, ``aoflagger``, ``vistok``), auto-reusing ``_work/``
    stages from prior runs.
  - ``vistok rescue-image``: Evaluate rescued-band calibration survival,
    ``B(nu)`` smoothness, and ``tclean`` imaging (shared-clean, rescued-only,
    full vistok, full comparator).

Every flagger CLI default is derived directly from ``FlaggerConfig()`` so
there is zero API/CLI drift.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from visibility_tokenizer.contracts import ROLES, FlaggerConfig


def parse_chan_extend_frac(value: str | float | None) -> float | None:
    """Parse ``--chan-extend-frac`` accepting ``'none'`` or a float in ``(0, 1]``."""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("none", "null", "off", "disable", "disabled"):
            return None
        try:
            fval = float(s)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid --chan-extend-frac value {value!r}: expected float in (0, 1] or 'none'"
            ) from exc
    else:
        fval = float(value)
    if not (0.0 < fval <= 1.0):
        raise argparse.ArgumentTypeError(
            f"--chan-extend-frac must be in (0, 1] or 'none', got {value!r}"
        )
    return fval


def add_flagger_args(parser: argparse.ArgumentParser) -> None:
    """Add ``FlaggerConfig`` arguments with defaults derived directly from ``FlaggerConfig()``."""
    defaults = FlaggerConfig()
    grp = parser.add_argument_group("flagger parameters (defaults from FlaggerConfig)")
    grp.add_argument(
        "--resolution",
        type=float,
        default=defaults.resolution,
        help=f"Leiden clustering resolution (default: {defaults.resolution})",
    )
    grp.add_argument(
        "--chan-extend-frac",
        type=parse_chan_extend_frac,
        default=defaults.chan_extend_frac,
        metavar="FLOAT|none",
        help=(
            "Extend channel to 100%% flagged once this fraction of live pixels is flagged; "
            f"'none' disables (default: {defaults.chan_extend_frac})"
        ),
    )
    grp.add_argument(
        "--sample-size",
        type=int,
        default=defaults.sample_size,
        help=f"Number of pixels sampled for Leiden clustering (default: {defaults.sample_size})",
    )
    grp.add_argument(
        "--pca-dims",
        type=int,
        default=defaults.pca_dims,
        help=f"PCA dimensions before kNN graph construction (default: {defaults.pca_dims})",
    )
    grp.add_argument(
        "--knn",
        type=int,
        default=defaults.knn,
        help=f"Nearest neighbors for Leiden graph (default: {defaults.knn})",
    )
    grp.add_argument(
        "--phase-cos-floor",
        type=float,
        default=defaults.phase_cos_floor,
        help=(
            "Phase coherence floor for calibrator vs low-flux target regime "
            f"(default: {defaults.phase_cos_floor})"
        ),
    )
    grp.add_argument(
        "--role",
        choices=ROLES,
        default=None,
        help="calibrator or target. Required for flag; elsewhere omitted means detect from the data",
    )
    grp.add_argument(
        "--hidden-dim",
        type=int,
        default=defaults.hidden_dim,
        help=f"Hidden layer width of per-field 1-antenna 18D MLP head (default: {defaults.hidden_dim})",
    )
    grp.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help=f"Random seed for sampling, clustering, and head training (default: {defaults.seed})",
    )
    grp.add_argument(
        "--head-scope",
        choices=("ref_ant", "all"),
        default=defaults.head_scope,
        help=(
            "Head training pixels: the reference antenna's share of the sample (ref_ant), "
            "or every labelled sample pixel with held-out-antenna validation (all) "
            f"(default: {defaults.head_scope})"
        ),
    )


def flagger_config_from_args(args: argparse.Namespace) -> FlaggerConfig:
    """Construct a validated ``FlaggerConfig`` from parsed CLI arguments."""
    return FlaggerConfig(
        resolution=args.resolution,
        chan_extend_frac=args.chan_extend_frac,
        sample_size=args.sample_size,
        pca_dims=args.pca_dims,
        knn=args.knn,
        phase_cos_floor=args.phase_cos_floor,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
        head_scope=args.head_scope,
        role=args.role,
    )


def _add_common_io_args(parser: argparse.ArgumentParser, *, model_required: bool) -> None:
    parser.add_argument("ms", help="Path to CASA Measurement Set")
    parser.add_argument(
        "--model",
        required=model_required,
        default=None,
        help="Path to frozen encoder bundle directory (config.json + model.safetensors)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory (stores _work/, report.json, and plots/)",
    )
    parser.add_argument(
        "--field",
        type=int,
        nargs="+",
        default=None,
        help="FIELD_ID(s) to process (default: all fields with cross-correlation rows)",
    )
    parser.add_argument(
        "--spw",
        type=int,
        nargs="+",
        default=None,
        help="DATA_DESC_ID(s) to process (default: all)",
    )
    parser.add_argument("--data-column", default="DATA", help="MS visibility column (default: DATA)")
    parser.add_argument("--device", default="auto", help="Torch device (default: auto)")
    parser.add_argument(
        "--allow-prefix",
        default=None,
        help="Only write to an MS under this directory (default: the MS's own directory)",
    )
    parser.add_argument(
        "--clean-work",
        action="store_true",
        default=False,
        help="Delete _work/ intermediate cache upon completion (kept by default)",
    )
    parser.add_argument(
        "--no-plots",
        dest="make_plots",
        action="store_false",
        default=True,
        help="Skip diagnostic plot generation",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``vistok`` argument parser."""
    ap = argparse.ArgumentParser(
        prog="vistok",
        description="Visibility Tokenizer v3: zero-retraining radio interferometry RFI flagger.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # ---- vistok flag ----
    p_flag = sub.add_parser(
        "flag",
        help="Flag a Measurement Set with the per-field 1-antenna 18D + ext75 pipeline.",
    )
    _add_common_io_args(p_flag, model_required=True)
    p_flag.add_argument(
        "--action",
        choices=("apply", "calculate"),
        default="apply",
        help="apply: write FLAG to MS (with backup); calculate: masks & report only (default: apply)",
    )
    p_flag.add_argument(
        "--clear-first",
        action="store_true",
        default=False,
        help="Ignore pre-existing MS flags when writing final FLAG",
    )
    p_flag.add_argument(
        "--no-flagbackup",
        dest="flagbackup",
        action="store_false",
        default=True,
        help="Skip .flagversions backup before writing flags",
    )
    add_flagger_args(p_flag)

    # ---- vistok benchmark ----
    p_bench = sub.add_parser(
        "benchmark",
        help="Benchmark vistok against CASA (tfcrop, rflag) and AOFlagger with calibration.",
    )
    _add_common_io_args(p_bench, model_required=False)
    p_bench.add_argument(
        "--comparators",
        nargs="+",
        default=["none", "tfcrop", "rflag", "aoflagger", "vistok"],
        help="Flaggers to compare (default: none tfcrop rflag aoflagger vistok)",
    )
    p_bench.add_argument(
        "--telescope",
        default="auto",
        help="AOFlagger strategy preset (auto, vla, meerkat, generic) or .lua path",
    )
    p_bench.add_argument("--tfcrop-cutoff", type=float, default=4.0)
    p_bench.add_argument("--applymode", default="calflagstrict")
    p_bench.add_argument("--combine-spw-gain", action="store_true", default=False)
    p_bench.add_argument("--edge-trim-frac", type=float, default=0.05)
    p_bench.add_argument(
        "--image",
        action="store_true",
        default=False,
        help="Also run continuum tclean imaging across comparators",
    )
    p_bench.add_argument(
        "--target-type",
        choices=("calibrator", "target"),
        default="calibrator",
    )
    p_bench.add_argument("--niter", type=int, default=None)
    add_flagger_args(p_bench)

    # ---- vistok rescue-image ----
    p_rescue = sub.add_parser(
        "rescue-image",
        help="Evaluate rescued-band calibration survival, B(nu) smoothness, and tclean imaging.",
    )
    _add_common_io_args(p_rescue, model_required=False)
    p_rescue.add_argument(
        "--comparator",
        default="rflag",
        help="Comparator flagger to evaluate rescued data against (default: rflag)",
    )
    p_rescue.add_argument(
        "--telescope",
        default="auto",
        help="AOFlagger strategy preset if comparator is aoflagger (default: auto)",
    )
    p_rescue.add_argument(
        "--target-type",
        choices=("calibrator", "target"),
        default="calibrator",
    )
    p_rescue.add_argument(
        "--weighting",
        choices=("briggs", "natural", "uniform"),
        default="briggs",
    )
    p_rescue.add_argument("--robust", type=float, default=0.5)
    p_rescue.add_argument("--niter", type=int, default=None)
    p_rescue.add_argument("--imsize", type=int, default=None)
    p_rescue.add_argument("--cell-arcsec", type=float, default=None)
    p_rescue.add_argument("--chan-flag-thresh", type=float, default=0.90)
    p_rescue.add_argument("--vistok-keep-thresh", type=float, default=0.50)
    p_rescue.add_argument("--keep-images", action="store_true", default=False)
    add_flagger_args(p_rescue)

    # ---- vistok target-image ----
    p_tgt = sub.add_parser(
        "target-image",
        help="Calibrate a target from its calibrators after rflag and after vistok, and image it.",
    )
    for role in ("flux-cal", "phase-cal", "target"):
        p_tgt.add_argument(
            f"--{role}",
            nargs=2,
            metavar=("MS", "RUN"),
            required=True,
            help=f"{role} single-field MS and its `vistok flag`/`benchmark` --out dir",
        )
    p_tgt.add_argument("--out", required=True, help="Output directory")
    p_tgt.add_argument("--concat", required=True, help="Scratch path for the joined MS (made once)")
    p_tgt.add_argument("--refant", required=True, help="Reference antenna, e.g. ea18")
    p_tgt.add_argument("--tfcrop-cutoff", type=float, default=4.0)
    p_tgt.add_argument("--chan-flag-thresh", type=float, default=0.90)
    p_tgt.add_argument("--vistok-keep-thresh", type=float, default=0.50)
    p_tgt.add_argument(
        "--allow-prefix",
        default=None,
        help="Only write to an MS under this directory (default: each MS's own directory)",
    )

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point registered as ``vistok``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "target-image":
        from visibility_tokenizer.eval.target import run_target_image
        from visibility_tokenizer.viz import plot_target_compare

        report = run_target_image(
            *args.flux_cal,
            *args.phase_cal,
            *args.target,
            args.out,
            concat=args.concat,
            refant=args.refant,
            tfcrop_cutoff=args.tfcrop_cutoff,
            chan_flag_thresh=args.chan_flag_thresh,
            vistok_keep_thresh=args.vistok_keep_thresh,
            allow_prefix=args.allow_prefix,
            plot_fn=plot_target_compare,
        )
        print(f"wrote {Path(args.out) / 'target_image_report.json'} and {report['plot']}")
        return 0

    config = flagger_config_from_args(args)

    from visibility_tokenizer import workflows

    if args.command == "flag":
        if args.role is None or not args.field or len(args.field) != 1:
            parser.error("flag needs --role calibrator|target and exactly one --field")
        report = workflows.run_flag_workflow(
            ms=args.ms,
            model_dir=args.model,
            out_dir=args.out,
            config=config,
            action=args.action,
            fields=args.field,
            dd_ids=args.spw,
            data_column=args.data_column,
            device=args.device,
            clear_first=args.clear_first,
            flagbackup=args.flagbackup,
            allow_prefix=args.allow_prefix,
            clean_work=args.clean_work,
            make_plots=args.make_plots,
        )
        print(f"wrote {Path(args.out) / 'report.json'} ({len(report.get('fields', []))} field(s))")
        return 0

    if args.command == "benchmark":
        report = workflows.run_benchmark_workflow(
            ms=args.ms,
            out_dir=args.out,
            model_dir=args.model,
            config=config,
            comparators=tuple(args.comparators),
            fields=args.field,
            dd_ids=args.spw,
            data_column=args.data_column,
            device=args.device,
            telescope=args.telescope,
            tfcrop_cutoff=args.tfcrop_cutoff,
            applymode=args.applymode,
            combine_spw_gain=args.combine_spw_gain,
            edge_trim_frac=args.edge_trim_frac,
            run_imaging=args.image,
            target_type=args.target_type,
            niter=args.niter,
            allow_prefix=args.allow_prefix,
            clean_work=args.clean_work,
            make_plots=args.make_plots,
        )
        print(
            f"wrote {Path(args.out) / 'benchmark_report.json'} "
            f"({len(report.get('fields', []))} field(s))"
        )
        return 0

    if args.command == "rescue-image":
        report = workflows.run_rescue_image_workflow(
            ms=args.ms,
            out_dir=args.out,
            model_dir=args.model,
            config=config,
            comparator=args.comparator,
            fields=args.field,
            dd_ids=args.spw,
            data_column=args.data_column,
            device=args.device,
            telescope=args.telescope,
            target_type=args.target_type,
            weighting=args.weighting,
            robust=args.robust,
            niter=args.niter,
            imsize=args.imsize,
            cell_arcsec=args.cell_arcsec,
            chan_flag_thresh=args.chan_flag_thresh,
            vistok_keep_thresh=args.vistok_keep_thresh,
            keep_images=args.keep_images,
            allow_prefix=args.allow_prefix,
            clean_work=args.clean_work,
            make_plots=args.make_plots,
        )
        print(
            f"wrote {Path(args.out) / 'rescue_report.json'} "
            f"({len(report.get('fields', []))} field(s))"
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
