"""2x2 Leiden cluster diagnostic plot for finished vistok run directories.

Inputs: <run_dir>/_work/field*/02_cluster/{sample_latent,clusterer}.npz
        (from `vistok flag` / `benchmark` / `rescue-image`).
Output: <run_dir>/plots/cluster_diagnostics.png (one per field work dir; field name appended
        when a run has more than one field).

Run: pixi run -e dev python scripts/cluster_plot.py <run_dir> [more run dirs]
"""

from __future__ import annotations

import sys
from pathlib import Path

from visibility_tokenizer.viz import plot_cluster_diagnostics


def main(run_dirs: list[str]) -> None:
    for rd in map(Path, run_dirs):
        works = sorted((rd / "_work").glob("field*"))
        if not works:
            raise SystemExit(f"{rd}: no _work/field* directory")
        for w in works:
            name = "cluster_diagnostics.png" if len(works) == 1 else f"cluster_diagnostics_{w.name}.png"
            out, _ = plot_cluster_diagnostics(
                w / "02_cluster" / "sample_latent.npz",
                w / "02_cluster" / "clusterer.npz",
                rd / "plots" / name,
            )
            print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
