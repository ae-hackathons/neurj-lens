#!/usr/bin/env bash
# The WorkspaceBench pilot: five arms, six families, the fitted read layers, one judge for all.
# Run from a WorkspaceBench checkout (github.com/camila-blank/workspace-bench) with NL and NBL_FITS set.
set -euo pipefail
NL="${NL:?path to the neuron-lens checkout}"
HERE="${HERE:-$(cd "$(dirname "$0")/.." && pwd)}"
: "${NBL_FITS:?comma-separated S fits from fit_pilot.sh}"
export NBL_FITS PYTHONPATH="$NL:$HERE:${PYTHONPATH:-}" WSB_BANK_ROOT=adapted/qwen3-8b
FAMILIES="${FAMILIES:-model_multihop multihop wrong_intermediate association multilingual_st relational_multihop}"
ARMS="${ARMS:-SameFitTokens NeuronsFit NeuronsOnlyFit NeuronsShuffled NeuronsIdentity}"   # IdentityTokens optional
LIMIT="${LIMIT:-0}"              # LIMIT=10 for the first look (check the decision on centring, README step 3)
OUT="${OUT:-outputs/nbl_pilot}"
for arm in $ARMS; do
  for fam in $FAMILIES; do
    # produce resumes from an existing file, so a rerun after a code change would keep stale readouts; RESUME=1 keeps them
    [ "${RESUME:-0}" = 1 ] || rm -f "$OUT/readouts/$arm/$fam.jsonl"
    uv run wsbench produce family="$fam" method="nbl.wsb:$arm" model=Qwen/Qwen3-8B \
      revision=b968826d9c46dd6066d109eabc6255188de91218 dataset=none limit="$LIMIT" \
      out="$OUT/readouts/$arm/$fam.jsonl"
  done
  uv run wsbench run families="${FAMILIES// /,}" readouts_root="$OUT/readouts/$arm" out="$OUT/judged/$arm" layers="${JUDGE_LAYERS:-11,14,16,18,20,22,25,27,29,32,34}"
done
