#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=64G
#SBATCH --output=/mnt/polished-lake/home/theo/neu-j-lens/logs/%x-%j.out
# Per-layer residual means over the lens corpus (scripts/residual_stats.py), for NBL_STATS centring (README decision 4).
# Every fitted layer, the bench's and the census-only ones.
set -eo pipefail
source /mnt/polished-lake/home/theo/neu-j-lens/nbl/slurm/env.sh
mkdir -p $ROOT/out/stats
python $HERE/scripts/residual_stats.py --model Qwen/Qwen3-8B --corpus $NL/data/corpus/dclm.jsonl --docs "${DOCS:-500}" \
  --layers 11,12,14,16,18,20,22,25,26,27,28,29,30,32,34 --out $ROOT/out/stats/qwen3-8b-dclm-${DOCS:-500}.pt
python -c "import torch; s = torch.load('$ROOT/out/stats/qwen3-8b-dclm-${DOCS:-500}.pt'); print({L: round(v.norm().item(), 1) for L, v in s['mean'].items()}, s['positions'], 'positions')"
