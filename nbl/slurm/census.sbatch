#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=96G
#SBATCH --output=/mnt/polished-lake/home/theo/neu-j-lens/logs/%x-%j.out
# The census for one read layer: identity pools if its fit is missing, fitted pools (per target) if present.
# sbatch --job-name=neuj-census-L14 --time=... slurm/census.sbatch 14
set -eo pipefail
source /mnt/polished-lake/home/theo/neu-j-lens/nbl/slurm/env.sh
L=${1:?read layer}
fit=$NL/data/fits/s-qwen3-8b-L36-from$((L + 1))-dclm.pt
if [ -f "$fit" ] && [ "${IDENTITY:-0}" != 1 ]; then
  python $HERE/scripts/census.py --fit "$fit" --out $ROOT/out/census/fit --per-target --queries
else
  python $HERE/scripts/census.py --layer "$L" --identity-only --out $ROOT/out/census/identity --per-target --queries
fi
echo "done $(date -Is)"
