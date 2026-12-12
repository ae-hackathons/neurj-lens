# 06-limits: Conclusion and limitations (~30 s)

Heading: `CONCLUSION`. Message: what NeurJ gives, honestly bounded.

Sources: `runs/wi-centred/REVIEW.md` (labels name categories: on the Beethoven item the closest label is "classical
composers (Beethoven, Mozart, Bach)"), `runs/gated-local/RESULTS.md` (firing rate 0.20% of 884,736 poles ≈ 1,800 per
token), the Neuron Lens catalog (blind check AUROC 0.82).

## Beats

### 1. `conclusion` (~8 s)
Script: "So: NeurJ reads hidden states in units the model actually uses, so every readout can be checked against the
run, and wired into a graph."
- One statement in three short parts that build: "reads hidden states in the model's own units" → "checked against
  the run" (a "yes" `checkMark`) → "wired into a graph" (a tiny 3-node dashed graph glyph in accent).

### 2. `limits` (~14 s)
Script: "It has real limits: it's only as good as its labels; choosing which active units to show is unsolved; the
graph's edges aren't computed or tested; and the evidence is just ten items." (Changed 12-12 after the judge run.)
- Heading text "Limitations" (text color). Four cards in a 2 × 2 grid, arriving on the four sentences:
  1. **Only as good as its labels.** "Blind check AUROC 0.82. Labels name categories: 'classical composers
     (Beethoven, Mozart, Bach)'."
  2. **Choosing units to show is unsolved.** "About 1,800 units fire at every token; generic ones crowd the list."
  3. **The graph is a sketch.** "Edges not computed. Cross-word edges need this prompt's own gradients."
  4. **Small evidence.** "10 items from one benchmark task. Judge: NeurJ 8, J-lens 3."
- Card titles ≥ 32 px in `text`; body ≥ 26 px in `dim`.

### 3. `next` (~7 s, last beat: hold still ≥ 4 s at the end)
Script: "Next: test the graph by ablating its units, and solve unit selection before scoring the full benchmark."
- Put the next-step text in ONE constant at the top of the script (`const NEXT = "…"`), because it may change:
  "Next: test the graph by ablating its units, and solve unit selection before scoring the full benchmark."
- The cards dim; the next-step line arrives large; end on "NeurJ" small in accent, bottom right.

### Added 12-12: `relevance` beat (22 s), between `conclusion` and `limits` (Theo: relate to Keenan's white-box RL as a
method improvement, and to eval and training awareness)
Script: "Why it matters: Keenan's white-box RL rewards a model when its claims about its own internals check out. NeurJ
readouts are exactly such claims, checkable at every layer. And a model may know it's being tested or trained without
saying so; NeurJ could read that mid-network. Neither is tested yet."
Source: Keenan's retreat deck "Bitter-Lesson-Pilled Interpretability" (claude.ai artifact 30fded8a…, slides `rlir`,
`nla`): RLIR = RL from Internal Rewards, "reward the model when its claims about its own mechanisms check out".
- Heading "Why it matters"; two cards in the limits-grid style: "White-box RL (Keenan's RLIR)" and "Eval and training
  awareness", each a need, then an accent "NeurJ" part. Pill "proposed uses · not tested yet".
- No catalog label is shown for eval awareness: the catalog is not on the laptop, so none was checked.
