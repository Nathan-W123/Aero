#!/usr/bin/env bash
# Render the 3D layers of the video into ../layers/png/<NN_name>/%04d.png, one pass (one Chromium
# page) after another.  Each pass writes its timing to ../layers/logs/pass_<name>.json.
# usage: ./render_layers_3d.sh [pass ...]      (default: all passes below, in this order)
#   passes: background_road road_shadow car arrow fluid inset car_gloss car_cp
set -euo pipefail
cd "$(dirname "$0")"
PASSES=("$@")
[ ${#PASSES[@]} -eq 0 ] && PASSES=(background_road road_shadow car arrow fluid inset car_gloss car_cp)
for p in "${PASSES[@]}"; do
  t0=$(date +%s.%N)
  node capture_layers.mjs "$p" span 2>&1 | grep -v "GPU stall"
  t1=$(date +%s.%N)
  printf '%s: %.1f s wall (page load included)\n' "$p" "$(echo "$t1 - $t0" | bc)"
done
