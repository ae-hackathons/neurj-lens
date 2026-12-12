#!/bin/bash
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=96G
#SBATCH --output=/mnt/polished-lake/home/theo/neu-j-lens/logs/%x-%j.out
# One S fit seeded at block L's output: sbatch --job-name=neuj-fit-L14 --time=... slurm/fit.sbatch 14
# 02_fit.py saves every 10 min and resumes onto an existing file, so a timed-out fit can be resubmitted.
set -eo pipefail
source /mnt/polished-lake/home/theo/neu-j-lens/nbl/slurm/env.sh
L=${1:?read layer}
cd $NL
python scripts/02_fit.py --lens S --model Qwen/Qwen3-8B --source $((L + 1)) --targets mid,out \
  --docs "${DOCS:-250}" --device cuda
ls -la $NL/data/fits/s-qwen3-8b-L36-from$((L + 1))-dclm.pt
echo "done $(date -Is)"
