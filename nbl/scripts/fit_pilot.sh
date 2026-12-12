#!/usr/bin/env bash
# Shared fits for both pilot tracks: one forward (S-lens) sweep per read layer, seeded at that block's output.
# Run from a Neuron Lens checkout (github.com/stdlogits/neuron-lens) on a GPU box. Runs one fit per GPU index 0..n-1 at once;
# on fewer GPUs set SERIAL=1 GPUS=0. A sweep from layer L costs 35 - L layers, so the late fits are the cheap ones.
# Output: data/fits/s-qwen3-8b-L36-from<L+1>-dclm.pt per layer (mid + out targets, even/odd halves; ~9.7 GB each)
set -euo pipefail
LAYERS="${LAYERS:-11 14 16 18 20 22 25 27 29 32 34}"   # WorkspaceBench's read grid for Qwen3-8B
DOCS="${DOCS:-250}"              # check the split-half line it prints; go to 500 if the mid layers look noisy
i=0
for L in $LAYERS; do
  CUDA_VISIBLE_DEVICES="${GPUS:-$i}" python scripts/02_fit.py --lens S --model Qwen/Qwen3-8B \
    --source $((L + 1)) --targets mid,out --docs "$DOCS" --device cuda &
  i=$((i + 1))
  [ -n "${SERIAL:-}" ] && wait
done
wait
