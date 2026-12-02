#!/usr/bin/env bash
# Flag one field of your Measurement Set with vistok.
#
# Usage: examples/flag_ms.sh <ms> <field_id> <calibrator|target> <out_dir> [calculate|apply] [device]
#   ms        path to your MS
#   field_id  one FIELD_ID to flag (see listobs)
#   role      calibrator or target, you decide
#   out_dir   where masks, report.json and plots/ go
#   action    calculate (default): masks and report only, MS untouched
#             apply: also write FLAG (a .flagversions backup is made first)
#   device    torch device, e.g. cuda:0 or cpu (default: auto)
#
# Example: examples/flag_ms.sh /data/my_obs.ms 2 calibrator runs/my_obs_f2
set -euo pipefail
[ $# -ge 4 ] || { sed -n '4,13p' "$0"; exit 1; }

ms=$(realpath "$1"); field=$2; role=$3; out=$4; action=${5:-calculate}; device=${6:-auto}
repo=$(cd "$(dirname "$0")/.." && pwd)

pixi run --manifest-path "$repo/pyproject.toml" -e flag vistok flag "$ms" \
    --field "$field" \
    --role "$role" \
    --model "$repo/model" \
    --out "$out" \
    --action "$action" \
    --device "$device"
