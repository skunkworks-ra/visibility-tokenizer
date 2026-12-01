"""Image a target after tfcrop + rflag and after vistok, calibrated from its calibrators.

Same as `vistok target-image` (src/visibility_tokenizer/eval/target.py), which holds
the procedure; this script only forwards its arguments.

Inputs: one single-field MS per role (flux/bandpass calibrator, phase calibrator,
target), each with its finished `vistok flag` or `vistok benchmark` run directory.
Output in --out: target_image_report.json, target_images.npz, caltables, img_* CASA
images, plots/target_compare_rflag.png.

Run: pixi run -e bench python scripts/target_image.py \
    --flux-cal <ms> <run> --phase-cal <ms> <run> --target <ms> <run> \
    --out <dir> --concat <scratch.ms> --refant <ant> --allow-prefix <scratch_dir>
"""

from __future__ import annotations

import sys

from visibility_tokenizer.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["target-image", *sys.argv[1:]]))
