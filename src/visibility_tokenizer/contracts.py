"""Shared frozen JSON-serializable data contracts for visibility-tokenizer v3.

Stdlib + NumPy only. No torch, casatools, aoflagger, or plotting imports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

# ---------------------------------------------------------------------------
# Single source of truth for default v3 flagger hyperparameters
# ---------------------------------------------------------------------------

DEFAULT_RESOLUTION: float = 4.0
DEFAULT_CHAN_EXTEND_FRAC: float = 0.75
DEFAULT_SAMPLE_SIZE: int = 200_000
DEFAULT_PCA_DIMS: int = 20
DEFAULT_KNN: int = 15
DEFAULT_PHASE_COS_FLOOR: float = 0.95
DEFAULT_HIDDEN_DIM: int = 64
DEFAULT_SEED: int = 0
DEFAULT_HEAD_SCOPE: str = "ref_ant"
HEAD_SCOPES: tuple[str, ...] = ("ref_ant", "all")
ROLES: tuple[str, ...] = ("calibrator", "target")

T = TypeVar("T", bound="_JsonContract")


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (tuple, list)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_jsonable(v) for v in obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    return obj


def _coerce_int_dict(raw: dict[str, Any] | None, val_fn: Any) -> dict[int, Any]:
    if not raw:
        return {}
    return {int(k): val_fn(v) for k, v in raw.items()}


class _JsonContract:
    """Mixin providing dict/JSON round-trip serialization for frozen dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_json(cls: type[T], text: str) -> T:
        return cls.from_dict(json.loads(text))

    @classmethod
    def read_json(cls: type[T], path: str | Path) -> T:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlaggerConfig(_JsonContract):
    """Single source of truth for per-field 1-antenna 18D flagger parameters."""

    resolution: float = DEFAULT_RESOLUTION
    chan_extend_frac: float | None = DEFAULT_CHAN_EXTEND_FRAC
    sample_size: int = DEFAULT_SAMPLE_SIZE
    pca_dims: int = DEFAULT_PCA_DIMS
    knn: int = DEFAULT_KNN
    phase_cos_floor: float = DEFAULT_PHASE_COS_FLOOR
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    seed: int = DEFAULT_SEED
    head_scope: str = DEFAULT_HEAD_SCOPE
    role: str | None = None  # given by the user; None falls back to detection

    def __post_init__(self) -> None:
        if self.head_scope not in HEAD_SCOPES:
            raise ValueError(f"head_scope must be one of {HEAD_SCOPES}, got {self.head_scope!r}")
        if self.role is not None and self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES} or None, got {self.role!r}")
        if self.resolution <= 0.0:
            raise ValueError(f"resolution must be > 0, got {self.resolution}")
        if self.chan_extend_frac is not None and not (0.0 < float(self.chan_extend_frac) <= 1.0):
            raise ValueError(
                f"chan_extend_frac must be in (0, 1] or None, got {self.chan_extend_frac}"
            )
        if self.sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {self.sample_size}")
        if self.pca_dims < 1:
            raise ValueError(f"pca_dims must be >= 1, got {self.pca_dims}")
        if self.knn < 1:
            raise ValueError(f"knn must be >= 1, got {self.knn}")
        if not (-1.0 <= float(self.phase_cos_floor) <= 1.0):
            raise ValueError(
                f"phase_cos_floor must be in [-1, 1], got {self.phase_cos_floor}"
            )
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlaggerConfig:
        cef = data.get("chan_extend_frac", DEFAULT_CHAN_EXTEND_FRAC)
        return cls(
            resolution=float(data.get("resolution", DEFAULT_RESOLUTION)),
            chan_extend_frac=None if cef is None else float(cef),
            sample_size=int(data.get("sample_size", DEFAULT_SAMPLE_SIZE)),
            pca_dims=int(data.get("pca_dims", DEFAULT_PCA_DIMS)),
            knn=int(data.get("knn", DEFAULT_KNN)),
            phase_cos_floor=float(data.get("phase_cos_floor", DEFAULT_PHASE_COS_FLOOR)),
            hidden_dim=int(data.get("hidden_dim", DEFAULT_HIDDEN_DIM)),
            seed=int(data.get("seed", DEFAULT_SEED)),
            head_scope=str(data.get("head_scope", DEFAULT_HEAD_SCOPE)),
            role=data.get("role"),
        )


@dataclass(frozen=True)
class FlagAccounting(_JsonContract):
    """Unified flag-fraction accounting with explicit parallel-hand and all-corr denominators."""

    label: str
    parallel_hand_flagged: int
    parallel_hand_total: int
    parallel_hand_pct: float
    all_corr_flagged: int | None = None
    all_corr_total: int | None = None
    all_corr_pct: float | None = None
    live_flagged: int | None = None
    live_total: int | None = None
    live_pct: float | None = None
    per_spw_parallel_pct: dict[int, float] = field(default_factory=dict)
    per_spw_all_corr_pct: dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlagAccounting:
        return cls(
            label=str(data["label"]),
            parallel_hand_flagged=int(data["parallel_hand_flagged"]),
            parallel_hand_total=int(data["parallel_hand_total"]),
            parallel_hand_pct=float(data["parallel_hand_pct"]),
            all_corr_flagged=(
                None if data.get("all_corr_flagged") is None else int(data["all_corr_flagged"])
            ),
            all_corr_total=(
                None if data.get("all_corr_total") is None else int(data["all_corr_total"])
            ),
            all_corr_pct=(
                None if data.get("all_corr_pct") is None else float(data["all_corr_pct"])
            ),
            live_flagged=(
                None if data.get("live_flagged") is None else int(data["live_flagged"])
            ),
            live_total=(
                None if data.get("live_total") is None else int(data["live_total"])
            ),
            live_pct=None if data.get("live_pct") is None else float(data["live_pct"]),
            per_spw_parallel_pct=_coerce_int_dict(data.get("per_spw_parallel_pct"), float),
            per_spw_all_corr_pct=_coerce_int_dict(data.get("per_spw_all_corr_pct"), float),
        )


@dataclass(frozen=True)
class FieldData(_JsonContract):
    """Metadata and file pointers for an extracted Measurement Set field."""

    field_id: int
    field_name: str
    native_dir: str
    dd_ids: tuple[int, ...]
    dd_to_spw: dict[int, int]
    nchan_per_dd: dict[int, int]
    nrows_per_dd: dict[int, int]
    npol: int
    corr_names: tuple[str, ...]
    ant_names: tuple[str, ...]
    ms_path: str | None = None

    @property
    def native_path(self) -> Path:
        return Path(self.native_dir)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FieldData:
        return cls(
            field_id=int(data["field_id"]),
            field_name=str(data["field_name"]),
            native_dir=str(data["native_dir"]),
            dd_ids=tuple(int(x) for x in data["dd_ids"]),
            dd_to_spw=_coerce_int_dict(data["dd_to_spw"], int),
            nchan_per_dd=_coerce_int_dict(data["nchan_per_dd"], int),
            nrows_per_dd=_coerce_int_dict(data["nrows_per_dd"], int),
            npol=int(data["npol"]),
            corr_names=tuple(str(x) for x in data["corr_names"]),
            ant_names=tuple(str(x) for x in data["ant_names"]),
            ms_path=None if data.get("ms_path") is None else str(data["ms_path"]),
        )


@dataclass(frozen=True)
class RegimeDecision(_JsonContract):
    """Result of automatic coherent-calibrator vs. thermal-target regime detection."""

    coherent_sky: bool
    sky_resultant: float
    sky_med_cos: float
    threshold: float = DEFAULT_PHASE_COS_FLOOR
    effective_good_ids: tuple[int, ...] = ()
    incoherent_only_ids: tuple[int, ...] = ()
    ref_ant: int | None = None
    ref_ant_name: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RegimeDecision:
        return cls(
            coherent_sky=bool(data["coherent_sky"]),
            sky_resultant=float(data["sky_resultant"]),
            sky_med_cos=float(data["sky_med_cos"]),
            threshold=float(data.get("threshold", DEFAULT_PHASE_COS_FLOOR)),
            effective_good_ids=tuple(int(x) for x in data.get("effective_good_ids", ())),
            incoherent_only_ids=tuple(int(x) for x in data.get("incoherent_only_ids", ())),
            ref_ant=None if data.get("ref_ant") is None else int(data["ref_ant"]),
            ref_ant_name=(
                None if data.get("ref_ant_name") is None else str(data["ref_ant_name"])
            ),
        )


@dataclass(frozen=True)
class MaskSet(_JsonContract):
    """Named collection of per-DDID boolean masks (`spw{dd}_{label}.npy`) and provenance."""

    label: str
    mask_dir: str
    spw_files: dict[int, str]
    accounting: FlagAccounting | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def mask_path(self) -> Path:
        return Path(self.mask_dir)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaskSet:
        acc = data.get("accounting")
        return cls(
            label=str(data["label"]),
            mask_dir=str(data["mask_dir"]),
            spw_files=_coerce_int_dict(data.get("spw_files"), str),
            accounting=None if acc is None else FlagAccounting.from_dict(acc),
            provenance=dict(data.get("provenance") or {}),
        )


@dataclass(frozen=True)
class CalibrationResult(_JsonContract):
    """Calibration and calibrated-spectrum metrics for one mask (with fault isolation)."""

    label: str
    ok: bool
    error: str | None = None
    pre_cal: FlagAccounting | None = None
    post_cal: FlagAccounting | None = None
    ratio_median: float | None = None
    ratio_mad: float | None = None
    ratio_p01: float | None = None
    ratio_p99: float | None = None
    ratio_min: float | None = None
    ratio_max: float | None = None
    furthest_dev: float | None = None
    n_valid_channels: int = 0
    n_total_channels: int = 0
    edge_trim_frac: float = 0.05
    bp_smoothness_rms: float | None = None
    work_dir: str | None = None
    per_spw_metrics: dict[int, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationResult:
        pre = data.get("pre_cal")
        post = data.get("post_cal")
        opt_f = lambda k: None if data.get(k) is None else float(data[k])
        per_spw_raw = data.get("per_spw_metrics") or {}
        per_spw = {
            int(k): {str(mk): float(mv) for mk, mv in v.items()}
            for k, v in per_spw_raw.items()
        }
        return cls(
            label=str(data["label"]),
            ok=bool(data["ok"]),
            error=None if data.get("error") is None else str(data["error"]),
            pre_cal=None if pre is None else FlagAccounting.from_dict(pre),
            post_cal=None if post is None else FlagAccounting.from_dict(post),
            ratio_median=opt_f("ratio_median"),
            ratio_mad=opt_f("ratio_mad"),
            ratio_p01=opt_f("ratio_p01"),
            ratio_p99=opt_f("ratio_p99"),
            ratio_min=opt_f("ratio_min"),
            ratio_max=opt_f("ratio_max"),
            furthest_dev=opt_f("furthest_dev"),
            n_valid_channels=int(data.get("n_valid_channels", 0)),
            n_total_channels=int(data.get("n_total_channels", 0)),
            edge_trim_frac=float(data.get("edge_trim_frac", 0.05)),
            bp_smoothness_rms=opt_f("bp_smoothness_rms"),
            work_dir=None if data.get("work_dir") is None else str(data["work_dir"]),
            per_spw_metrics=per_spw,
        )


@dataclass(frozen=True)
class ImageStats(_JsonContract):
    """Continuum or rescued-band tclean imaging summary statistics."""

    label: str
    ok: bool
    error: str | None = None
    image_path: str | None = None
    peak_jy_beam: float | None = None
    off_source_rms_jy_beam: float | None = None
    dynamic_range: float | None = None
    model_flux_jy: float | None = None
    flux_ratio: float | None = None
    eff_freq_ghz: float | None = None
    bandwidth_ghz: float | None = None
    frac_bw: float | None = None
    norm_thermal_rms_jy_beam: float | None = None
    deconvolver: str | None = None
    nterms: int = 1
    cell_arcsec: float | None = None
    imsize: int | None = None
    beam_major_arcsec: float | None = None
    beam_minor_arcsec: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImageStats:
        opt_f = lambda k: None if data.get(k) is None else float(data[k])
        opt_s = lambda k: None if data.get(k) is None else str(data[k])
        return cls(
            label=str(data["label"]),
            ok=bool(data["ok"]),
            error=opt_s("error"),
            image_path=opt_s("image_path"),
            peak_jy_beam=opt_f("peak_jy_beam"),
            off_source_rms_jy_beam=opt_f("off_source_rms_jy_beam"),
            dynamic_range=opt_f("dynamic_range"),
            model_flux_jy=opt_f("model_flux_jy"),
            flux_ratio=opt_f("flux_ratio"),
            eff_freq_ghz=opt_f("eff_freq_ghz"),
            bandwidth_ghz=opt_f("bandwidth_ghz"),
            frac_bw=opt_f("frac_bw"),
            norm_thermal_rms_jy_beam=opt_f("norm_thermal_rms_jy_beam"),
            deconvolver=opt_s("deconvolver"),
            nterms=int(data.get("nterms", 1)),
            cell_arcsec=opt_f("cell_arcsec"),
            imsize=None if data.get("imsize") is None else int(data["imsize"]),
            beam_major_arcsec=opt_f("beam_major_arcsec"),
            beam_minor_arcsec=opt_f("beam_minor_arcsec"),
        )


@dataclass(frozen=True)
class RescuedReport(_JsonContract):
    """Rescued-band calibration survival and imaging report for vistok vs. one comparator."""

    dataset: str
    field_name: str
    comparator: str
    rescued_pixel_count: int
    total_pixel_count: int
    rescued_pixel_pct: float
    rescued_survival_pct: float | None = None
    rescued_ratio_median: float | None = None
    rescued_ratio_mad: float | None = None
    rescued_ratio_p99: float | None = None
    rescued_furthest_dev: float | None = None
    bp_smoothness_rescued_rms: float | None = None
    bp_smoothness_shared_rms: float | None = None
    rescued_windows_ghz: tuple[tuple[float, float], ...] = ()
    rescued_spw_chans: dict[int, tuple[int, ...]] = field(default_factory=dict)
    shared_clean_image: ImageStats | None = None
    rescued_only_image: ImageStats | None = None
    vistok_full_image: ImageStats | None = None
    comparator_full_image: ImageStats | None = None
    rms_reduction_pct: float | None = None
    dr_gain_ratio: float | None = None
    cross_field_transfer_ok: bool | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RescuedReport:
        opt_f = lambda k: None if data.get(k) is None else float(data[k])
        opt_img = lambda k: None if data.get(k) is None else ImageStats.from_dict(data[k])
        windows = tuple(
            (float(w[0]), float(w[1])) for w in (data.get("rescued_windows_ghz") or ())
        )
        spw_chans = {
            int(k): tuple(int(c) for c in v)
            for k, v in (data.get("rescued_spw_chans") or {}).items()
        }
        cft = data.get("cross_field_transfer_ok")
        return cls(
            dataset=str(data["dataset"]),
            field_name=str(data["field_name"]),
            comparator=str(data["comparator"]),
            rescued_pixel_count=int(data["rescued_pixel_count"]),
            total_pixel_count=int(data["total_pixel_count"]),
            rescued_pixel_pct=float(data["rescued_pixel_pct"]),
            rescued_survival_pct=opt_f("rescued_survival_pct"),
            rescued_ratio_median=opt_f("rescued_ratio_median"),
            rescued_ratio_mad=opt_f("rescued_ratio_mad"),
            rescued_ratio_p99=opt_f("rescued_ratio_p99"),
            rescued_furthest_dev=opt_f("rescued_furthest_dev"),
            bp_smoothness_rescued_rms=opt_f("bp_smoothness_rescued_rms"),
            bp_smoothness_shared_rms=opt_f("bp_smoothness_shared_rms"),
            rescued_windows_ghz=windows,
            rescued_spw_chans=spw_chans,
            shared_clean_image=opt_img("shared_clean_image"),
            rescued_only_image=opt_img("rescued_only_image"),
            vistok_full_image=opt_img("vistok_full_image"),
            comparator_full_image=opt_img("comparator_full_image"),
            rms_reduction_pct=opt_f("rms_reduction_pct"),
            dr_gain_ratio=opt_f("dr_gain_ratio"),
            cross_field_transfer_ok=None if cft is None else bool(cft),
            provenance=dict(data.get("provenance") or {}),
        )


__all__ = [
    "DEFAULT_CHAN_EXTEND_FRAC",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_KNN",
    "DEFAULT_PCA_DIMS",
    "DEFAULT_PHASE_COS_FLOOR",
    "DEFAULT_RESOLUTION",
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SEED",
    "CalibrationResult",
    "FieldData",
    "FlagAccounting",
    "FlaggerConfig",
    "ImageStats",
    "MaskSet",
    "RegimeDecision",
    "RescuedReport",
]
