# 01-blind-spot: The blind spot (~24 s)

Heading: `THE BLIND SPOT`. Message: a token lens reads a hidden state as the next token it would become, so content
the model uses but never says next stays out of view.

Sources: `workspace-bench/adapted/qwen3-8b/wrong_intermediate.json` (item
`composition_composer-Q1537300-death_year`, its `evidence` samples) and the J-lens readouts
`runs/wi-centred/readouts/SameFitTokens/wrong_intermediate.jsonl` (top 10 tokens per cell, read at layers 12–34).

## Beats

### 1. `title` (~6 s)
(12-12, Theo: spoken and on screen, small dim line at the bottom: "thanks to Zach for bringing up a similar (if not the
 same) idea over dinner". Beat 13.5 s.)
Script: "This is the NeurJ lens: it reads a language model through its own labelled neurons."
- No heading on this beat is fine if the clip's heading would compete: use `headingOpacity: 0` for it.
- Big title "NeurJ" (accent), subtitle "reading a model through its own labelled neurons" (text), small line
  "Qwen3-8B · WorkspaceBench" (dim).

### 2. `prompt` (~9 s)
Script: "Asked when the composer of the Great Mass in C minor died, Qwen3-8B silently picks the wrong composer,
Beethoven."
- The prompt, in mono: `Fact: The composer of Great Mass in C minor died in the year` → the model's completion
  **1827** (7 of 10 samples).
- The hidden step, drawn as a dashed "inside the model" bubble between prompt and answer: composer = **Beethoven**
  (asked for the composer directly, the model says Beethoven in 10 of 10 samples). Beethoven died in 1827.
- A small correction note: the Great Mass in C minor is Mozart's (died 1791).

### 3. `grid` (~8 s)
Script: "The Jacobian lens shows Mozart in twenty-five readouts, and never the word Beethoven: only the fragment
'ethoven'."
- A grid of J-lens readouts: 11 rows (layers 12, 14, 16, 18, 20, 22, 26, 28, 30, 32, 34, deeper lower or higher, your
  choice, labelled in mono) × 14 columns, one per prompt token:
  `Fact` `:` `The` `composer` `of` `Great` `Mass` `in` `C` `minor` `died` `in` `the` `year`. Each cell is a small
  square (154 cells). Draw cells empty (track), then light them.
- Cells whose top 10 tokens include " Mozart" (25 cells), as [layer, position index]:
  `[[12,9],[14,9],[16,9],[18,9],[20,9],[22,3],[22,9],[26,3],[26,4],[26,9],[28,3],[28,4],[28,9],[30,3],[30,4],[30,9],
  [30,13],[32,3],[32,4],[32,9],[32,13],[34,3],[34,4],[34,9],[34,13]]` → fill in `second`, label "Mozart".
- Cells whose top 10 include the fragment "ethoven" (13 cells):
  `[[12,4],[12,7],[12,8],[14,6],[14,7],[14,8],[16,6],[16,8],[16,9],[18,8],[26,9],[28,3],[30,3]]` → mark them
  distinctly (e.g. an outlined or hatched cell in `dim`). Four cells are in both lists; show both marks.
- Cells containing "Beethoven" as a whole word: none.
- A tally beside or below the grid: `Mozart 25` · `Beethoven 0` · `"ethoven" 13` · `of 154 readouts`.

### 4. `line` (~6 s, last beat: hold still ≥ 4 s at the end)
Script: "A token lens reads a hidden state as the next token it would become. Anything else stays out of view."
- One statement, large: "A token lens reads a hidden state as the next token it would become."
- Below, smaller: "Whatever never becomes a next token stays out of view."
- The grid may shrink and stay faint behind/aside, or leave; keep the frame calm.
