# Sourced by every Andromeda job: the neuj env, the shared caches, offline Hugging Face, the local catalog snapshot.
ROOT=/mnt/polished-lake/home/theo/neu-j-lens
export NL=$ROOT/neuron-lens HERE=$ROOT/nbl WSB=$ROOT/workspace-bench
ENV=/mnt/polished-lake/home/theo/envs/neuj
export PATH=$ENV/bin:$PATH LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_CACHE=/mnt/polished-lake/cache/huggingface/hub HF_HUB_OFFLINE=1
export NBL_CATALOG=$HF_HUB_CACHE/datasets--stdlogits--neuron-lens-qwen3/snapshots/33c2bcade58259945cf745938c928cf551ed12e3/qwen3-8b
export PYTHONPATH=$NL:$HERE:${PYTHONPATH:-}
echo "host $(hostname) job ${SLURM_JOB_ID:-} start $(date -Is) nbl $(cat $HERE/COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
