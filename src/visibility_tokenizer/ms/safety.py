"""Scratch-path safety guard and variable-nchan-safe .flagversions backup/restore.

Lazy-imports `casatools` and `casatasks` so `check_scratch_path` works without CASA.
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SCRATCH_PREFIX: str | None = None  # no default: callers must name the scratch directory


def _casatools_table() -> Any:
    from casatools import table

    return table()


def check_scratch_path(
    ms: str | Path,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
) -> str:
    """Refuse any path outside `allow_prefix` using resolved path containment
    (`Path.resolve().is_relative_to(...)`), immune to sibling-prefix collisions
    and symlink escapes.

    Returns the resolved path string so callers can pass it directly to CASA.
    """
    resolved = Path(ms).resolve()
    if allow_prefix is None:
        raise PermissionError(
            f"refusing to touch {resolved}: no scratch directory given (--allow-prefix)."
        )
    prefix = Path(allow_prefix).resolve()
    if not resolved.is_relative_to(prefix):
        raise PermissionError(
            f"refusing to touch {resolved}: outside {prefix}. "
            "Never write flags to a science measurement set."
        )
    return str(resolved)


def _validate_version_name(version_name: str) -> str:
    if not version_name or "/" in version_name or "\\" in version_name or ".." in version_name:
        raise ValueError(f"invalid flag backup version_name: {version_name!r}")
    return version_name


def _copy_flag_column_varshape(src_t: Any, dst_t: Any, dd_col: np.ndarray | None) -> None:
    """Copy `FLAG` from `src_t` to `dst_t` safely even when rows have different
    `(ncorr, nchan)` shapes across `DATA_DESC_ID`s."""
    nrow = int(src_t.nrows())
    if nrow == 0:
        return

    if dd_col is not None and len(dd_col) == nrow:
        for dd in np.unique(dd_col):
            rows = np.flatnonzero(dd_col == dd).tolist()
            src_sel = src_t.selectrows(rows)
            dst_sel = dst_t.selectrows(rows)
            try:
                try:
                    dst_sel.putcol("FLAG", src_sel.getcol("FLAG"))
                except RuntimeError:
                    for r in rows:
                        dst_t.putcell("FLAG", int(r), src_t.getcell("FLAG", int(r)))
            finally:
                dst_sel.close()
                src_sel.close()
        return

    for r in range(nrow):
        dst_t.putcell("FLAG", r, src_t.getcell("FLAG", r))


def save_ms_flagbackup(
    ms: str | Path,
    version_name: str | None = None,
    *,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
    comment: str = "Saved by visibility-tokenizer v3 before applying flags",
) -> str:
    """Save a reversible `<ms>.flagversions/flags.<version>` backup before
    modifying `FLAG`.

    Uses `casatasks.flagmanager` on full Measurement Sets and falls back to a
    variable-`nchan`-safe direct `FLAG` table copy on minimal synthetic MSs.
    Refuses any MS outside `allow_prefix`.
    """
    ms_str = check_scratch_path(ms, allow_prefix)
    vname = (
        _validate_version_name(version_name)
        if version_name is not None
        else dt.datetime.now(dt.timezone.utc).strftime("vistok_%Y%m%d_%H%M%S")
    )

    try:
        from casatasks import flagmanager

        flagmanager(
            vis=ms_str,
            mode="save",
            versionname=vname,
            comment=comment,
            merge="replace",
        )
        if (Path(f"{ms_str}.flagversions") / f"flags.{vname}").exists():
            return vname
    except Exception:
        pass

    fv_dir = Path(f"{ms_str}.flagversions")
    fv_dir.mkdir(parents=True, exist_ok=True)
    dest = fv_dir / f"flags.{vname}"
    if dest.exists():
        shutil.rmtree(dest)

    src_t = _casatools_table()
    src_t.open(ms_str)
    dst_t = _casatools_table()
    try:
        nrow = int(src_t.nrows())
        fdesc = src_t.getcoldesc("FLAG")
        has_flag_row = "FLAG_ROW" in src_t.colnames()
        dd_col = (
            np.asarray(src_t.getcol("DATA_DESC_ID"))
            if "DATA_DESC_ID" in src_t.colnames() and nrow > 0
            else None
        )
        desc: dict[str, dict[str, Any]] = {
            "FLAG": {
                "valueType": fdesc.get("valueType", "boolean"),
                "dataManagerType": "StandardStMan",
                "dataManagerGroup": "SSM",
                "option": 0,
                "maxlen": 0,
                "comment": "",
                "ndim": 2,
            }
        }
        if has_flag_row:
            desc["FLAG_ROW"] = {
                "valueType": "boolean",
                "dataManagerType": "StandardStMan",
                "dataManagerGroup": "SSM",
                "option": 0,
                "maxlen": 0,
                "comment": "",
            }
        dst_t.create(str(dest), desc, nrow=nrow)
        _copy_flag_column_varshape(src_t, dst_t, dd_col)
        if has_flag_row and nrow > 0:
            dst_t.putcol("FLAG_ROW", np.asarray(src_t.getcol("FLAG_ROW"), dtype=bool))
    finally:
        dst_t.close()
        src_t.close()

    vlist = fv_dir / "FLAG_VERSION_LIST"
    existing = vlist.read_text(encoding="utf-8") if vlist.exists() else ""
    line = f"{vname} : {comment}\n"
    if f"{vname} :" not in existing:
        vlist.write_text(existing + line, encoding="utf-8")
    return vname


def restore_ms_flagbackup(
    ms: str | Path,
    version_name: str,
    *,
    allow_prefix: str | Path | None = DEFAULT_SCRATCH_PREFIX,
) -> None:
    """Restore `<ms>.flagversions/flags.<version_name>` into `ms`'s `FLAG`
    (and `FLAG_ROW` if present) safely across variable-`nchan` SPWs."""
    ms_str = check_scratch_path(ms, allow_prefix)
    vname = _validate_version_name(version_name)
    src = Path(f"{ms_str}.flagversions") / f"flags.{vname}"
    if not src.exists():
        raise FileNotFoundError(f"flag backup not found: {src}")

    src_t = _casatools_table()
    src_t.open(str(src))
    dst_t = _casatools_table()
    dst_t.open(ms_str, nomodify=False)
    try:
        if int(src_t.nrows()) != int(dst_t.nrows()):
            raise ValueError(
                f"flag backup {src} has {src_t.nrows()} rows vs {dst_t.nrows()} in {ms_str}"
            )
        dd_col = (
            np.asarray(dst_t.getcol("DATA_DESC_ID"))
            if "DATA_DESC_ID" in dst_t.colnames() and dst_t.nrows() > 0
            else None
        )
        _copy_flag_column_varshape(src_t, dst_t, dd_col)
        if (
            "FLAG_ROW" in src_t.colnames()
            and "FLAG_ROW" in dst_t.colnames()
            and dst_t.nrows() > 0
        ):
            dst_t.putcol("FLAG_ROW", np.asarray(src_t.getcol("FLAG_ROW"), dtype=bool))
    finally:
        dst_t.close()
        src_t.close()


__all__ = [
    "DEFAULT_SCRATCH_PREFIX",
    "check_scratch_path",
    "restore_ms_flagbackup",
    "save_ms_flagbackup",
]
