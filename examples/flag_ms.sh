#!/usr/bin/env bash
# Flag one field of your Measurement Set with vistok.
#
# Usage: examples/flag_ms.sh <ms> <field_id> <out_dir> [calculate|apply] [device]
#   ms        path to your MS. vistok only writes to an MS under --allow-prefix,
#             which this script sets to the MS's own directory. Work on a copy.
#   field_id  FIELD_ID to flag (see listobs). Pass several as "0 2".
#   out_dir   where masks, report.json and plots/ go
#   action    calculate (default): masks and report only, MS untouched
#             apply: also write FLAG (a .flagversions backup is made first)
#   device    torch device, e.g. cuda:0 or cpu (default: auto)
#
# Example: examples/flag_ms.sh /data/scratch/my_obs.ms 2 runs/my_obs_f2
set -euo pipefail
[ $# -ge 3 ] || { sed -n '4,13p' "$0"; exit 1; }

ms=$(realpath "$1"); field=$2; out=$3; action=${4:-calculate}; device=${5:-auto}
repo=$(cd "$(dirname "$0")/.." && pwd)

# shellcheck disable=SC2086  # field may hold several ids
pixi run --manifest-path "$repo/pyproject.toml" -e flag vistok flag "$ms" \
    --field $field \
    --model "$repo/model" \
    --out "$out" \
    --action "$action" \
    --device "$device" \
    --allow-prefix "$(dirname "$ms")"
