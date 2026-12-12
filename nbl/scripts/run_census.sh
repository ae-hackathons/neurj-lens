#!/usr/bin/env bash
# The N-share census on the pilot layers: the identity pool needs no fit and can start at once; the fitted pools
# need the fits from fit_pilot.sh. Set NL to the Neuron Lens checkout (its package must be importable).
set -euo pipefail
NL="${NL:?path to the neuron-lens checkout}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$NL:$HERE"
LAYERS="${LAYERS:-11 14 16 18 20 22 25 27 29 32 34}"
OUT="${OUT:-$HERE/out/census}"
for L in $LAYERS; do
  fit="$NL/data/fits/s-qwen3-8b-L36-from$((L + 1))-dclm.pt"
  if [ -f "$fit" ]; then
    python "$HERE/scripts/census.py" --fit "$fit" --out "$OUT/fit" --per-target --queries
  else
    echo "no fit for L$L yet: identity pools only"
    python "$HERE/scripts/census.py" --layer "$L" --identity-only --out "$OUT/identity" --queries
  fi
done
