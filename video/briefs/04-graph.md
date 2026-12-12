# 04-graph: Wired into a graph (~52 s)

Heading: `WIRED INTO A GRAPH`. This is now the video's central argument, so it gets more room than before. Message:
because every NeurJ line is a unit that really fired, lines at different tokens and layers can be nodes of a graph;
same-token edges come from the forecast itself, split by source unit; a graph could then prune units that fired but
don't lead to the answer. Tokens can't be a graph. **Be honest throughout: no edge has been computed and nothing here
has been tested.** Keep a visible "proposed · not computed or tested" pill whenever edges or pruning are on screen.

The worked example is the German item `de-place-up-down` (the Spanish cerca item was removed from the whole video:
nothing about near/far, cerca, lejos, or any ablation may appear).

Sources: `runs/gated-local/diag/multilingual_st.jsonl` and `runs/gated-local/readouts/GatedFit/multilingual_st.jsonl`
for `de-place-up-down`. Each node is a unit that some read's NeurJ forecast named and that fired at that token:
activation ≥ its catalog top-0.1% threshold; × is activation / threshold. A unit's × at a token does not depend on
which read named it.

## Beats

### 1. `nodes` (~12 s)
Script: "Because every line is a unit that really fired, lines at different tokens and layers become nodes: opposition
on 'Gegenteil', up on 'oben', below and German right before 'unten'."
- A token × depth plane as now: columns are the prompt's 11 real tokens `Das` `Geg` `ente` `il` `von` `"` `ob` `en`
  `"` `ist` `"` (pitch must shrink so all fit), rows are depth from about L18 (bottom) to L35 (top), a few layer ticks
  in mono. The output **unten** sits top right, beyond the last column.
- Nodes appear in groups timed to the words, as accent-soft pills (layer, short label, ×):

  | group | column | layer | label | fired |
  |---|---|---|---|---|
  | opposition | `il` (end of Gegenteil) | L20 | contrast and opposition | 7.2× |
  | opposition | `il` | L24 | opposite, reverse, inverse | 6.7× |
  | up | `en` (end of oben) | L18 | height, up/down motion | 3.4× |
  | up | `en` | L25 | upper or top boundaries | 5.2× |
  | below | final `"` | L29 | top/bottom position words | 3.6× |
  | below | final `"` | L31 | above, below, upper, lower | 19.0× |
  | below | final `"` | L34 | 'below' (下面, underneath) | 8.5× |
  | German | final `"` | L35 | German function words | 9.1× |
  | wrong language (beat 3 only) | final `"` | L30 | Spanish and French text | 15.8× |
  | wrong language (beat 3 only) | final `"` | L35 | Polish and Slavic words | 4.0× |

  Also available if a node is needed: final `"` L31 German prefixes (un-, ver-, durch, auf) 33.7×; final `"` L35 downward,
  below (下, down) 6.3×. Two nodes share a layer in the final column (L35 ×2 once the wrong-language ones arrive):
  offset them sideways (a second sub-column) rather than overlapping; keep every label ≥ 26 px.

### 2. `edges` (~13 s)
Script: "Edges at the same token come from the forecast itself, split by which earlier unit wrote it. Edges across
tokens run through attention and need this prompt's own gradients."
- Draw the two kinds in turn, timed to the two sentences:
  - same token (dashed, `text` colour): within the final column, L29 → L31 → L34, and L31, L34 and L35 German →
    **unten**; within `en`, L18 → L25; within `il`, L20 → L24.
  - across tokens (dotted, `dim`): `il` L24 → final L29; `en` L25 → final L29 and final L31.
- The two-line key as now ("same token: the forecast, split by source unit" / "across tokens: through attention, from
  this prompt's own gradients"), and the pill "proposed · not computed or tested".
- Optional, if it reads cleanly: on the first sentence, a tiny inline equation near the final column, e.g.
  `forecast(L31) = Σ over earlier units of what each wrote` (mono, ≥ 26 px). Skip it if it crowds the frame.

### 3. `prune` (~12 s)
Script: "That's where a graph would help: keep only the units with a path to 'unten', and drop the Spanish and Polish
ones. We haven't computed it yet."
- The two wrong-language nodes arrive in the final column (they fired: show their ×), with no edge to anything.
- Then the nodes on a path to **unten** brighten (their edges thicken slightly) while the two wrong-language nodes fade
  to ~30% with a small dim tag "no path → drop".
- A pill top-centre, outlined, not filled: "HYPOTHESIS · not computed". Keep the "proposed · not computed or tested"
  pill visible.

### 4. `table` (~9 s): keep as built
Script: "Tokens can't do this: they have no activation mid-network, and nothing reads one token readout and writes
another."
- The same three-row comparison (a graph needs / NeurJ units / J-lens tokens). Fade the graph out first.

### 5. `line` (~6 s, last beat: hold still ≥ 4 s at the end)
Script: "A token lens can label a graph. It can't be one."
- That sentence, large, centred, as now. Under it, small and dim (≥ 28 px): "the graph is proposed: no edge
  computed or tested yet".
