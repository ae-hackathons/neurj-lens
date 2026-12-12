#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=128G
#SBATCH --output=/mnt/polished-lake/home/theo/neu-j-lens/logs/%x-%j.out
# The gated Neu-J pilot (scripts/gated_pilot.py): ungated neurons-only, gated at q999 and q99, and fired-only
# readouts of one family's first LIMIT items, from the residual store and one forward pass per item:
#   sbatch --wckey=retreat-2026 --job-name=neuj-gated --time=00:30:00 slurm/gated.sbatch
# Centred with the same residual means as the look-centred readouts it is compared with.
set -eo pipefail
source /mnt/polished-lake/home/theo/neu-j-lens/nbl/slurm/env.sh
FAMILY=${FAMILY:-multilingual_st}
OUT=${OUT:-$ROOT/out/bench/gated-pilot}
STORE=${STORE:-$ROOT/out/store}
export NBL_STATS=${NBL_STATS:-$ROOT/out/stats/qwen3-8b-dclm-500.pt}
BENCH_LAYERS=${BENCH_LAYERS:-"12 14 16 18 20 22 26 28 30 32 34"}
for L in $BENCH_LAYERS; do
  f=$NL/data/fits/s-qwen3-8b-L36-from$((L + 1))-dclm.pt
  [ -f "$f" ] || { echo "no fit for layer $L: $f"; exit 1; }
  NBL_FITS=${NBL_FITS:+$NBL_FITS,}$f
done
export NBL_FITS WSB_BANK_ROOT=adapted/qwen3-8b
echo "stats $NBL_STATS out $OUT family $FAMILY limit ${LIMIT:-10}"
cd $WSB
python $HERE/scripts/gated_pilot.py --family "$FAMILY" --limit "${LIMIT:-10}" --out "$OUT" --store "$STORE" \
  --compare "$ROOT/out/bench/look-centred/readouts/NeuronsFit/$FAMILY.jsonl"
du -sh "$OUT"; echo "done $(date -Is)"
