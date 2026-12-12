# Gated Neu-J pilot: multilingual_st, 10 look items (2026-12-12)

The method (chosen 2026-12-12): keep Neu-J's forecast (atom · (h_L − μ_L) through the S-lens Jacobian) and show a unit
only if it actually fired on this prompt, at the same token t, at its own layer l′.

- **Fired** means the pole's SwiGLU activation is at least its catalog q999 (q99 as a sensitivity check). Thresholds are floored at 0.05.
- **Hard gate**, then rank by the forecast; 10 lines, deduplicated by label.
- **Neurons only**: the catalog has no per-head firing statistics.

The arms, all on the same S fits, labels and centring as Neu-J:

| Arm | What it is |
|---|---|
| Neu-J | the look-centred NeuronsFit readouts (neurons + query heads, ungated) |
| neurons-only | Neu-J without heads, ungated: isolates the head change |
| gated q999 / gated q99 | the gated method |
| fired-only | no forecast: every labelled pole of a layer after L that fired at t, ranked by act / q999 (the control) |
| J-space | SameFitTokens, our J-lens |

## How it was run (no GPU)

Andromeda was full: 166 jobs pending on priority, and Slurm's estimate for a 20-min job was Dec 16. So the pilot ran
on the laptop with `nbl/scripts/gated_from_dump.py`:

- **Forecast** from the look-centred NeuronsFit dump: each read's top 256 atoms, centred, before filtering.
- **Firing** from one fp32 CPU forward pass of Qwen3-8B per item (local HF cache, the bench's pinned revision).

The design asked for a 4,000-atom forecast pool, not 256. A gated read that finds 10 fired lines within the top 256
is identical under both pools, because ranking is by forecast either way. That held for **964 of 968 reads**. The 4
short reads are marked `pool_limited` in `diag/`.

The GPU version (`nbl/scripts/gated_pilot.py`, `nbl/slurm/gated.sbatch`, full pool) is on the cluster but was not
submitted.

Checks:

- **Same atoms, labels and order**: 9,537 / 9,537 neuron lines of the NeuronsFit readouts are found among the dumped
  atoms' labels.
- **Firing rate is in range**: q999 firings are 0.20% of (token, pole) pairs at positions ≥ 1, against 0.1% on the
  catalog corpus by definition. At position 0 (the attention sink, which the catalog excludes) the rate is 0.12%.

## What the gate removes

At every read layer, only **3.7–5.5 of Neu-J's top 10 (neurons-only) units actually fired** at q999. Roughly half of
today's Neu-J lines are units the forecast predicts but that are silent on this prompt.

Of the ~245 neuron atoms in each read's top 256, the number that fired at q999 per read layer:

| Read layer | L12–22 | L26–32 | L34 |
|---|---|---|---|
| Fired | 53–71 | 99–120 | 59 |

## The bench's deterministic legs (no judge)

| arm | language leg | content regex (items) | content-regex layers | wrong-language legs / item | gold mentions (all / L≥26) | gold #1 of 5 (all / L≥26) |
|---|---|---|---|---|---|---|
| J-space | 2 | 10 | 51 | 0.0 | 74* / 73* | 7* / 7* |
| Neu-J | 10 | 9 | 58 | 7.1 | 163 / 88 | 8 / 9 |
| neurons-only | 10 | 9 | 59 | 7.2 | 164 / 89 | 8 / 9 |
| **gated q999** | 10 | **10** | 69 | 7.7 | 194 / **122** | **9** / 9 |
| gated q99 | 10 | 9 | 64 | 7.0 | 197 / 115 | 8 / 9 |
| fired-only | 10 | 9 | **75** | 6.7 | **224** / 92 | 8 / 9 |

\* Gold mentions count the English option word, so J-space's native-language tokens ("unten", "fern") are undercounted.
On accepted forms J-space has the gold first at L≥26 on 10/10 (MULTILINGUAL_ST.md).

How the arms compare:

- **Heads add almost nothing here**: neurons-only ≈ Neu-J on every column.
- **The gate helps the content signal.**
  - Gold mentions rise 163 → 194; at L≥26, 88 → 122 (+39%). Content-regex layers rise 58 → 69.
  - fr-month-before-mar, the one item where Neu-J failed the content regex and ranked February third, now passes on
    one layer, with February first.
- **The gate does not fix the language leg's lack of specificity.** Neu-J still passes it for 7–8 wrong languages per
  item. The Romance/German generic units genuinely fire on any of these prompts.
- **Surface-form units survive where they fire, as predicted.** At the final ` "` token at L16–22 the gated lines are
  still quote-mark units (closing quotes, string-boundary punctuation).
- de-place-up-down still has "short" (via "short" homograph units) as the most-mentioned option.

## The control: fired-only (no Jacobian)

On all layers fired-only has more gold mentions (224) and content-regex layers (75) than the gated arm. At L≥26 the
gated arm leads (122 vs 92). On one item fired-only ranks the wrong option first (fr-month-after-may: July).

Fired-only is not a layer-L readout. It ranks every later layer's firing units at token t, so its lines are nearly the
same at L16 and L22 (de-place-up-down: German prefixes, Cyrillic endings, "above/below" directions). Its early-layer
reads show what the whole rest of the network does at that token, not what h_L carries.

On these 10 items, then:

- The forecast is what makes a read specific to its layer.
- The gate is what removes predicted-but-silent units.
- Neither changes the bottleneck found before: the content judge, plus `quote_ok` on partial labels.

## Judged: gated q999 (bench instrument, pinned Opus 5.5 judge)

Command:
`PULL=0 LIMIT=10 ARMS=GatedFit FAMILIES=multilingual_st SPEND_CAP=51 nbl/scripts/judge_local.sh gated-local`.
Results are in `judged/GatedFit/multilingual_st/results.json`. The row is `complete=False` only because a `limit=`
run is a smoke run by definition; no cell was missing.

**pass_rate 0/10.** The content judge picked the gold option on **7/10**:

- **Gold picked (7):** de-place-near-far, de-place-up-down, de-size-big-small, es-place-near-far, es-size-big-small,
  fr-month-before-mar, fr-order-first-last.
- **Cannot tell (2):** es-half-four, fr-month-after-may.
- **Wrong option (1):** es-month-after-sep, where it picked November, quoting `all-caps "NO-VEMBER" style text`.

Every gold pick fails `digest.quote_ok`. The quote is verbatim, but it is half of one label, e.g.:

> writes far and remote (distance words)

taken from the label:

> fires on distance: far, remote, distant; writes far and remote (distance words)

Neu-J readouts declare `tokens10`, so each label is one token. A token line accepts only whole tokens, while a prose
line accepts any substring (`digest.line_holds`). The other legs pass on all 10: content regex 10/10, language leg
10/10.

What this does and does not show:

- **Instrument:** under the bench's instrument the gated arm scores 0 on these items, for the same reason Neu-J scored
  0/29 on wrong_intermediate.
- **If partial-label quotes counted:** up to 7/10. That holds only if the native-form check also passes, which was not
  verified.
- **No judged comparison:** ungated Neu-J was not judged on these items (~$12 an arm), so whether the gate changed the
  judge's picks is unknown. J-space would fail at least 8/10 here on the language leg alone.

Spend: $13.52 for this arm, and the ledger now stands at **$51.62** against the $50 budget (cap raised to $51 for the
verdicts). The cost broke down as:

| Stage | How sent | Cost |
|---|---|---|
| 110 per-layer digests | batch | $3.56 |
| 10 cross-layer digests (~145k input tokens each) | live | $8.74 |
| 10 MC verdicts (21–34k input tokens each) | live | $1.21 |

The spend cap is checked before each call, and the 10 verdicts ran concurrently after one check at $50.41. That is
why the run passed $51.

## Files

- `readouts/{NeuronsOnlyFit,GatedFit,GatedFitQ99,FiredOnly}/multilingual_st.jsonl` (+ sidecars). These are bench
  contract files, judgeable as they are.
- `diag/multilingual_st.jsonl`: per read, the pool, the fired counts, `pool_limited`, and each arm's lines as
  (layer, row, forecast score, act/q999).
- Scripts:
  - `nbl/scripts/gated_from_dump.py`: this run.
  - `nbl/scripts/gated_pilot.py`: the GPU version.
  - `nbl/nbl/gate.py`, `nbl/tests/test_gate.py`: the gate and its tests.
