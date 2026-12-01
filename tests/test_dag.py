"""Tier 1 dependency DAG tests: enforce 100% CASA-free and AOFlagger-free encoder/ and flagger/."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "visibility_tokenizer"
FORBIDDEN_TOP_LEVEL = {"casatools", "casatasks", "aoflagger"}
FORBIDDEN_INTERNAL = {"ms"}


def _iter_imported_roots(py_path: Path) -> set[tuple[str, int]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add((alias.name.split(".")[0], node.lineno))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and mod:
                found.add((mod.split(".")[0], node.lineno))
            elif node.level > 0 and mod:
                # Relative import like `from ..ms import ...`
                found.add((mod.split(".")[0], node.lineno))
            elif node.level > 0 and not mod:
                for alias in node.names:
                    found.add((alias.name.split(".")[0], node.lineno))
    return found


@pytest.mark.parametrize("pkg", ["encoder", "flagger"])
def test_static_ast_no_casa_aoflagger_or_ms(pkg: str) -> None:
    pkg_dir = SRC_ROOT / pkg
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"no python files found in {pkg_dir}"
    violations: list[str] = []
    forbidden = FORBIDDEN_TOP_LEVEL | FORBIDDEN_INTERNAL
    for py_path in py_files:
        for root, lineno in _iter_imported_roots(py_path):
            if root in forbidden:
                violations.append(f"{py_path.relative_to(SRC_ROOT)}:{lineno} imports {root!r}")
    assert not violations, "DAG violations:\n" + "\n".join(violations)


def test_runtime_import_blocked_casa_and_aoflagger() -> None:
    """Import contracts, encoder, and flagger in a fresh Python process with
    casatools, casatasks, aoflagger, and visibility_tokenizer.ms blocked."""
    code = """
import sys
for mod in ("casatools", "casatasks", "aoflagger", "visibility_tokenizer.ms"):
    sys.modules[mod] = None

import visibility_tokenizer.contracts
import visibility_tokenizer.encoder
import visibility_tokenizer.encoder.chunking
import visibility_tokenizer.encoder.features
import visibility_tokenizer.encoder.model
import visibility_tokenizer.encoder.dataset
import visibility_tokenizer.flagger
import visibility_tokenizer.flagger.cluster
import visibility_tokenizer.flagger.regime
import visibility_tokenizer.flagger.head
print("OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"DAG import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert res.stdout.strip() == "OK"
