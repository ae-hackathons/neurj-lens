# Prose-declared NeurJ vs J-lens on multilingual_st (10 items), 2026-12-12

Command (laptop, ESR OpenRouter key, pinned Opus 5.5 judge, summary aggregation, OpenRouter batches):
`ENVFILE=$HOME/Development/aestudio/esr/.env PULL=0 ARMS="GatedFitProse SameFitTokens" FAMILIES=multilingual_st
LEDGER=$PWD/runs/ledger-esr.jsonl SPEND_CAP=35 nbl/scripts/judge_local.sh prose-local items=<10 ids>`
Spend: $16.63 on runs/ledger-esr.jsonl ($13.70 NeurJ prose, $2.93 J-lens).

| arm | sampling | judge picks | quotes credited | language leg | item pass |
| --- | --- | --- | --- | --- | --- |
| NeurJ gated (runs/gated-local, as published) | tokens10 | 7 right, 2 cannot, 1 distractor | 0 of 7 (half-label quotes) | 10/10 | **0/10** |
| NeurJ gated, labels as prose (GatedFitProse) | prose1 | 8 right, 2 cannot | 8 of 8 | 10/10 | **8/10** (CI 0.5-1.0) |
| J-lens (SameFitTokens) | tokens10 | 7 right, 3 cannot | 7 of 7 | 3/10 | **3/10** (CI 0.0-0.6) |

Readouts: `readouts/GatedFitProse` is runs/gated-local GatedFit with each cell's 10 labels joined into one sample
("- label" bullets), declared prose1; `readouts/SameFitTokens` is a copy of runs/look/readouts/SameFitTokens.

Notes
- On meaning the two lenses are close (8 vs 7 right picks). The 8 vs 3 gap is the language leg.
- NeurJ's language leg is lenient: its labels name other languages too (wrong languages pass; 42-94 naming samples per
  item here). J-lens passes the leg only on the three German items, via ' Deutsch' in the top-10 at layers 12 and 22 on
  the token 'ente' (inside "Gegenteil"), not at the answer.
- Picks changed between the tokens10 and prose1 NeurJ runs on 3 items (es-half-four cannot->right, es-month-after-sep
  distractor->right, fr-month-before-mar right->cannot): the judge sees different digests. At n=10 expect +-2 items.
- prose1 was declared after the 0/10 was seen. Report both NeurJ numbers and the reason (NeurJ labels are sentences,
  like the NLA/s3d prose readers that the bench already declares prose1).
- `complete=False` in results.json because only 10 of the family's items were run.
