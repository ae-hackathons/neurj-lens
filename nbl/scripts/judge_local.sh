#!/usr/bin/env bash
# Judge WorkspaceBench readouts on this laptop, so the API key never goes to the cluster.
# - Pulls a run's readouts from Andromeda, then runs `wsbench run` per arm with the bench's pinned judge
#   (claude-opus-5-5, summaries and judging).
# - The judge goes through OpenRouter (nbl/openrouter_judge.py, via judge_site/sitecustomize.py): by default through
#   its Batch API at half price (BACKEND=live for the live endpoint).
# - The key is read from the hackathon folder's .env (OPENROUTER_API_KEY) and never printed.
# - SPEND_CAP (dollars) stops judging once the spend recorded in LEDGER reaches it. The default ledger is shared by
#   every run, so the cap is a budget across runs. A batch that would pass the cap is not submitted.
#   scripts/judge_local.sh look                                   # every arm of out/bench/look on the cluster
#   SPEND_CAP=50 ARMS=NeuronsFit FAMILIES=wrong_intermediate scripts/judge_local.sh pilot
#   PULL=0 ... (judge what is already here)   extra wsbench run keys after the run name (e.g. dry_run=True, items=a,b)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TOP=$(cd "$HERE/.." && pwd)
ENVFILE=${ENVFILE:-$(cd "$TOP/.." && pwd)/.env}
RUN=${1:?which run under out/bench on the cluster (look, look-centred, full, ...)}; shift
OPENROUTER_API_KEY=$(sed -n 's/^[[:space:]]*\(export[[:space:]]*\)\{0,1\}OPENROUTER_API_KEY=//p' "$ENVFILE" | head -1 | tr -d "\"' \r")
export OPENROUTER_API_KEY
[ -n "$OPENROUTER_API_KEY" ] || { echo "no OPENROUTER_API_KEY in $ENVFILE" >&2; exit 1; }
export NBL_JUDGE_VIA_OPENROUTER=1 WSB_BANK_ROOT=adapted/qwen3-8b PYTHONPATH="$HERE/judge_site:$HERE${PYTHONPATH:+:$PYTHONPATH}"
FAMILIES=${FAMILIES:-model_multihop,multihop,wrong_intermediate,association,multilingual_st,relational_multihop}
D=$TOP/runs/$RUN
mkdir -p "$D"
[ "${PULL:-1}" = 1 ] && rsync -az "aes-cluster:neu-j-lens/out/bench/$RUN/readouts/" "$D/readouts/"
ARMS=${ARMS:-$(ls "$D/readouts")}
# one row per Anthropic call (model, tokens, batch flag): what the spend cap counts
export WSB_TOKEN_LEDGER=${LEDGER:-$TOP/runs/ledger.jsonl}
[ -n "${SPEND_CAP:-}" ] && export NBL_SPEND_CAP=$SPEND_CAP
export WSB_JUDGE_BACKEND=${BACKEND:-batches}
# batch journal: a rerun re-attaches to batches still open instead of submitting them again
export WSB_JUDGE_BATCH_DIR=${BATCH_JOURNAL:-$D/batch-journal}  # one per concurrent process
# OpenRouter reserves max_tokens worth of credit per request at submit; smaller batches keep a submit under the balance
export WSB_JUDGE_BATCH_MAX_REQUESTS=${BATCH_MAX:-150}
# dollars of reservation (every request's full max_tokens) open at once on the shared key; ~$0.33 per digest request
export NBL_BATCH_MAX_RESERVE_USD=${RESERVE_CAP:-60}
export WSB_JUDGE_BATCH_POLL_SECONDS=${BATCH_POLL:-30}
status() {
  "$TOP/workspace-bench/.venv/bin/python" -c "
from nbl import openrouter_judge as oj
cap = '${SPEND_CAP:-none}'
print(f'OpenRouter credits left: \${oj.credits():.2f} (shared key); spent in {oj.os.environ[\"WSB_TOKEN_LEDGER\"]}: \${oj.ledger_spend():.2f} of cap {cap}')"
}
status || true
cd "$TOP/workspace-bench"
for arm in $ARMS; do
  echo "== $RUN $arm (backend $WSB_JUDGE_BACKEND)"
  # one family at a time: parallel families would compete for the batch reservation
  .venv/bin/wsbench run readouts_root="$D/readouts/$arm" out="$D/judged/$arm" families="$FAMILIES" \
    limit="${LIMIT:-0}" family_workers=1 "$@" || echo "== $RUN $arm: wsbench run exited $?" >&2
  status || true
done
