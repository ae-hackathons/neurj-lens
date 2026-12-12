#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=128G
#SBATCH --output=/mnt/polished-lake/home/theo/neu-j-lens/logs/%x-%j.out
# WorkspaceBench readouts for the arms given (no judging: that runs off the cluster, where the API key lives):
#   LIMIT=10 sbatch --job-name=neuj-bench-look --time=... slurm/bench.sbatch SameFitTokens NeuronsFit
# One process per arm (scripts/produce_arm.py: one model load and atom build for all families). Residuals go to one
# store (out/store), so they are captured once and any readout can be redone from them; each arm also dumps every
# read's top atoms (out/.../dump). NBL_FITS defaults to the fits for BENCH_LAYERS; produce_arm.py checks they cover
# the plan's layers before loading the model.
set -eo pipefail
source /mnt/polished-lake/home/theo/neu-j-lens/nbl/slurm/env.sh
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(SameFitTokens NeuronsFit NeuronsOnlyFit NeuronsShuffled NeuronsIdentity)
FAMILIES=${FAMILIES:-model_multihop,multihop,wrong_intermediate,association,multilingual_st,relational_multihop}
OUT=${OUT:-$ROOT/out/bench/full}
STORE=${STORE:-$ROOT/out/store}
# the bench's read layers for the adapted Qwen3-8B set (readplan.plan under WSB_BANK_ROOT): one fit each, from L+1
BENCH_LAYERS=${BENCH_LAYERS:-"12 14 16 18 20 22 26 28 30 32 34"}
if [ "${NOFITS:-0}" = 1 ]; then  # identity arms only (no transport): they read NBL_LAYERS
  unset NBL_FITS; export NBL_LAYERS=$(echo $BENCH_LAYERS | tr ' ' ,)
elif [ -z "$NBL_FITS" ]; then
  for L in $BENCH_LAYERS; do
    f=$NL/data/fits/s-qwen3-8b-L36-from$((L + 1))-dclm.pt
    [ -f "$f" ] || { echo "no fit for layer $L: $f"; exit 1; }
    NBL_FITS=${NBL_FITS:+$NBL_FITS,}$f
  done
fi
[ -n "$NBL_FITS" ] && export NBL_FITS
export WSB_BANK_ROOT=adapted/qwen3-8b
echo "fits: $NBL_FITS"; echo "out $OUT store $STORE limit ${LIMIT:-0} families $FAMILIES"
cd $WSB
for arm in "${ARMS[@]}"; do
  python $HERE/scripts/produce_arm.py --arm "$arm" --families "$FAMILIES" --out "$OUT" --store "$STORE" \
    --limit "${LIMIT:-0}" $([ "${RESUME:-0}" = 1 ] && echo --resume) ${READ_LAYERS:+--layers "$READ_LAYERS"}
done
du -sh "$OUT" "$STORE"; echo "done $(date -Is)"
