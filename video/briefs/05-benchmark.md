# 05-benchmark: Benchmark (~38 s)

Heading: `BENCHMARK · MULTILINGUAL_ST`. Two separate points, which must stay visibly separate: (a) an empirical win
that comes from the labels' vocabulary, not from the transport; (b) a theoretical claim about the transport, clearly
flagged as an untested hypothesis.

Sources: `runs/look-centred/MULTILINGUAL_ST.md` and `runs/gated-local/RESULTS.md` (10 items, the bench's own
automatic checks, not its LLM judge); readouts for item `de-place-up-down` at layer 30, final position:
`runs/look-centred/readouts/{SameFitTokens,NeuronsFit}/multilingual_st.jsonl`; `slides/PLAN.md` "Update (v3)".

## Beats

### 1. `task` (~9 s)
Script: "WorkspaceBench tests prompts like this one: a lens passes only if it shows the meaning and names the
language." (The prompt itself was introduced in clip 3.)
- `promptRow`: `Das` `Gegenteil` `von` `"` `oben` `"` `ist` `"` (last marked) → **unten**.
- Two requirement pills that the rest of the clip ticks off: "meaning: down" and "language: German".

### 2. `side` (~10 s)
Script: "The Jacobian lens shows 'below' in three languages, and says German only early in the prompt, never at the
answer. NeurJ's labels say it, because a label describes where a neuron fires, not what comes next." (Changed 12-12:
J-lens's top-10 has ' Deutsch' at layers 12 and 22 on 'ente' inside "Gegenteil", which the bench's language check
counts; it was "never says German".)
- Two panels, J-lens (second) left, NeurJ (accent) right, same read: layer 30, final quote.
- J-lens: `tokenRow` `below` `下方` `下面` `底部` `bottom` `向下` `_bottom` `.bottom` `unten` `下面是`. Under it:
  meaning ✓ ("yes" mark), language ✗ ("no" mark: "not at the answer").
- NeurJ: two `unitCard`s (no × needed; use `state: "forecast"`):
  L30 "fires on German function words and word fragments before a noun" and
  L30 "fires on directional position words: above, below, upper, lower, bottom". Highlight "German" and
  "below" if you can (e.g. bold via a second `text` call is fine, or just highlight the cards). Under: meaning ✓,
  language ✓.

### 3. `bars` (~9 s)
Script: "On the automatic checks, both show the meaning; NeurJ names the language ten times to three, but it names
others too. A win for the labels, not the transport." (Qualifier added 12-12, Theo: meaning bars labelled "(automatic check)"; under
the language bars "NeurJ names other languages too: here Chinese, Spanish, French…; German most often" — gated NeurJ on
de-place-up-down, 121 reads: German 95, Chinese 74, Spanish 60, French 50.)
- Two groups of horizontal bars on one 0–10 scale (use `bar`):
  "names the language": J-lens **3/10**, NeurJ **10/10** (12-12: the bench's own language leg in the judged run,
  `runs/prose-local/RESULTS.md`; it was 2/10, source not traced);
  "shows the meaning": J-lens **10/10**, NeurJ **10/10**.
- A pill: "a label win, not a transport win".
- Footnote (dim, ≥ 26 px): "10 items · the bench's automatic checks, not its judge · lenient: NeurJ also passes for
  some wrong languages · NeurJ with the firing check".

### 3b. `judge` (~16 s), simplified 12-12 (Theo: the words-vs-sentences distinction isn't important; neuron labels
are prose)
Script: "On the bench's judge, NeurJ passes eight of ten, the Jacobian lens three. But the gap is the language check,
which NeurJ passes too easily: it names wrong languages too. Pruning by graph might help."
Source: `runs/prose-local/RESULTS.md`.
- Two scores from the bench's pinned Opus 5.5 judge, same 10 items: NeurJ 8/10, J-lens 3/10.
- "The gap is the language check": a small table, right answer picked NeurJ 8 / J-lens 7, names the language 10 / 3.
  "NeurJ passes it too easily: 7–8 wrong languages pass too, per item" (gated arm 7.7).
- Pill: "graph pruning might help · untested".
- Footnote: "NeurJ with the firing check · pinned Opus 5.5 judge · labels scored as sentences (as single words: 0/10)".
- (Earlier versions: "0/10, half-label quotes not credited" with the picks grid; then three scores, words 0 / sentences
  8 / J-lens 3, with the half-label card. Both replaced.)

### 4. `hypothesis` (~10 s, last beat: hold still ≥ 4 s at the end)
Script: "Our untested hypothesis: stopping at each layer, NeurJ can see content the model uses and drops before the
output. A truncated Jacobian lens is the control."
- A clear pill at top: "HYPOTHESIS · untested" (accent outline, not a fill that reads as a result).
- Two small `strip`s (scale ~0.6): J-lens: "sees only what survives to the output"; NeurJ: "stops at each layer: can
  see content used mid-network, then dropped".
- Dim line: "Control: a truncated J-lens (the same transport to layer ℓ′, read in tokens). Not run."
