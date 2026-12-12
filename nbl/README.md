# Neuron-basis lens: pilot

Two tracks that share one set of fits on Qwen3-8B:

- **N-share census**: weights only, no judge. How much of each neuron pole's write a basis of later labelled
  neurons explains, against the token basis. This is the J-share of the Anthropic Fellows neuron-basis post with
  different atoms.
- **WorkspaceBench pilot**: five readout arms (a sixth optional) on six families of the bench's Qwen3-8B adapted set.

## Design decisions (settled before running)

1. **One fit per read layer serves both tracks, on the bench's whole read grid.** Neuron Lens's S-lens seeded at a
   block's output (`--source L+1`) gives, in one forward sweep, the averaged Jacobian from that point to every later
   MLP input (`mid`) and block output (`out`). A WorkspaceBench layer L is the same point, the output of block L. The
   pilot fits all 11 grid layers of Qwen3-8B (11 14 16 18 20 22 25 27 29 32 34), early to late: the bench credits an
   item at any layer, and late layers can hold content the token lens can't read too. A sweep from L costs 35 − L
   layers, so the grid is 137 layer-steps, about 3.8 full-lens fits (about 3 H100-hours at 250 documents). At the
   last two grid layers only L33–L35 neurons lie ahead, so the neuron readout there is close to a token readout;
   the census's attention-query column is the measure that can still show content the tokens miss.
2. **The token baseline comes from the same fit.** Token atoms are pulled back from the final residual through the
   fit's `out` transport, so the baseline is a J-lens under the same RelP rules, corpus and documents. Only the basis
   differs between the baseline and the proposed lens. The post's own J-lens files are a separate sanity check, not
   the baseline.
3. **Geometry follows the post.** Atoms are unit rows at the read layer, compared with a unit write by Euclidean
   cosine, fitted by nonnegative pursuit with at most 25 atoms, banded against 2,048 random directions fitted with
   the same atoms. The residual-metric variant (Neuron Lens findings §29) is deferred.
4. **Every bench arm scores the same way**: `atom · (h − μ)`, the magnitude-free cosine readout of the bench's J-lens
   arm of record. Centring (`NBL_STATS`) is off by default. Turn it on for all arms if a first look at ten items
   shows the same few labels topping every cell.
5. **Labels.** The bench readout shows the ten best unique labels across all later layers, as
   `fires on X; writes Y` (`NBL_LABEL=fires|writes` for the split runs). Poles with no label are dropped from the
   bench pool and kept in the census.
6. **Attention heads are atoms too, in both tracks.** A head reads a 128-dimensional subspace, so it enters as its
   4 strongest directions (top right singular vectors of `W diag(g)`), with both signs: query directions per head and
   key directions per key head (Qwen3-8B: 32 query heads and 8 key heads a layer). A whole subspace per head would let
   25 picks explain most of any vector. Block m's attention reads block m − 1's output, so its atoms are carried
   back through the fit's `out` transport. Bench lines read "attention looking for X; copies Y" (query side, from the
   head's `attends` and `writes` labels) and "marks this token for attention to X" (key side, the labels of the 4
   query heads sharing that key head, joined). The bench uses query-side atoms only, and at most 30% of a
   readout's lines may be head lines (`NBL_HEADS`, `NBL_HEAD_CAP`): in the Qwen3-0.6B smoke run, key-side lines for
   attention-sink heads filled 3 of the top 4 lines, since a sink key matches almost any vector. The census keeps
   both sides. The census reports neurons alone, heads alone, and both. The bench
   arm `NeuronsOnlyFit` drops heads, to measure what they add. Limits: Qwen3 normalizes each query and key, so
   direction matters more than size; a query only matters if a matching key exists earlier, so a head line means
   "disposed to look for X", not "attends to X here"; and with the 11-layer grid the neuron arms hold about 28 GB of
   atoms on the GPU.
7. **Both signs of every neuron go into the census.** Filter to the signs a neuron uses afterwards with the catalog's
   `acts` table, as the post does.
8. **250 fit documents**, raised to 500 if the split-half line the fit prints looks noisy.

Left open: the blind test of neuron-basis readouts against activating passages (after the census), the head rank
(4 directions per head; `--head-rank`), and a quicker first pass on a subset of layers.

## Run order

On a GPU box with checkouts of Neuron Lens (`NL=...`) and WorkspaceBench, and Hugging Face access:

1. **Now, no fit needed:** `NL=... scripts/run_census.sh` runs the identity pools (no transport) and the post's
   attention-query measure. It already answers whether later neurons read more of each write than tokens do.
2. **Fits** (about 3 H100-hours at 250 documents for the 11 grid layers, from the Neuron Lens checkout):
   `scripts/fit_pilot.sh`. On one GPU: `SERIAL=1 GPUS=0 scripts/fit_pilot.sh`. `LAYERS="14 20 25"` for a quicker first pass.
3. **First look:** `LIMIT=10 ARMS="SameFitTokens NeuronsFit" NBL_FITS=... scripts/run_bench.sh`, then read the
   readouts. Decide on centring (decision 4).
4. **In parallel:** `scripts/run_census.sh` again (now the fitted pools), and the full `scripts/run_bench.sh`.

## Decision rules for the full fit (fix before judging)

- Go if `NeuronsFit` beats `SameFitTokens` by at least 0.08 on the four core families pooled (model_multihop,
  multihop, wrong_intermediate, association), with the paired 95% interval above zero.
- Stop if `NeuronsFit` is close to `NeuronsShuffled`: the labels add nothing.
- Skip the full fit if `NeuronsIdentity` matches `NeuronsFit`: use identity transport.
- A gain on multilingual_st alone is a language-format effect and does not count.
- What heads add: `NeuronsFit` against `NeuronsOnlyFit`, expected mostly on relational_multihop and the late layers.
  Census: the share of poles that are low under tokens and neurons but high once heads are added.
- Census: among poles with low or middle J-share, the share with high N-share. The prediction is that the bench
  lines `NeuronsFit` gets credited for come from such poles.

## Files

| Path | What |
|---|---|
| `nbl/core.py` | Pursuit, neuron and head atoms, bands, query alignment, scoring. Pure torch, unit-tested. |
| `nbl/nlio.py` | Loading fits, weights, lobe signs, neuron labels and head labels through Neuron Lens. |
| `nbl/wsb.py` | WorkspaceBench methods: `SameFitTokens`, `NeuronsFit`, `NeuronsOnlyFit`, `NeuronsShuffled`, `NeuronsIdentity`, `IdentityTokens`. |
| `scripts/census.py` | The census for one layer. Writes `L<layer>.parquet` and `.json`. |
| `scripts/residual_stats.py` | Per-layer residual means for centring. |
| `scripts/*.sh` | Fits, census and bench pilot. |
| `tests/` | Unit tests, plus end-to-end tests on a fake six-layer Neuron Lens (`pytest tests`). |

Tested here on CPU with synthetic data only. The Neuron Lens and WorkspaceBench calls follow those repositories'
code as read on 2026-12-11 and have not run against the real model.

Family names: this set's `multihop` is the multi-token family (39 items; the bench's lens table calls it
`multihop_mt`), and `multilingual_st` is the single-token one (89 items; the table calls it `multilingual`).
