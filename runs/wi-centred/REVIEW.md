# wrong_intermediate, Neu-J vs J-lens: where the evidence is lost (2026-12-12)

Run: `runs/wi-centred` (centred, same S fit for both arms, layers 12–34). Scores: J-lens (SameFitTokens) 0.172 on the
12-01 judge and 0.103 on the published judge (= published J-lens 0.103); Neu-J (NeuronsFit) 0/29 on both.
Old-judge rerun: `runs/wi-centred-oldjudge`. Read dumps (top 256 atoms per read, before dedup/head cap):
`runs/wi-centred/dump/`. Five per-template review agents read every item's top 30 in both arms; their working files
are in the session scratchpad (`wi-agents/`), not kept.

## Where each item's B′ evidence ends up (Neu-J)

| Outcome | Items |
|---|---|
| Item-specific unit naming B′, shown, lost at the judge | Dante (quote = part of a label, fails the quote check); Bach ("musical notes and Bach works", old judge picked Bach, quote check failed) |
| B′ named only as one example in a multi-name label | Hemingway ("Alfred, Ernest, Albert…"; "Hemingway, Joyce, Kafka"), Poe ("writes Poe, Edgar…" is shown on all 9 novel items), Eminem (exemplar unit scoring 50–52 on three music items), Beethoven / Chopin ×2 / Mozart (template-wide composer units) |
| Below the 10-unit cut | Metallica (r28, item-specific), Chopin's Polish units (r26–27), Milton ("Coleridge, Milton", r39 in the top 256) |
| Attributes only (nationality, era, gender, movement) | Mozart (Austria), Alcott (Massachusetts, Civil War, female), More (Tudor, prison), Kahlo (gender, surrealist), Raphael (architect, Renaissance), Sheridan (Irish), Campanella (Argentina), Future (Southern US) |
| Nothing for B′ | Leibniz, Potter, Saroyan, Sullivan, Copland, Benegal, Cronenberg, El Greco, Monet, Botticelli, Police (B′ possibly mislabelled: content fits the band Madness) |

J-lens's 5 passes (Mozart, Hemingway, Poe, Dante, Milton) all come from a name token, mostly at the first relation
token (" was") at L26–34, item-specific (n ≤ 3 of 29 items). Where J-lens shows identity, Neu-J shows category
(person name, poet, composer) plus attributes.

## Problems, and which arm has them

| Problem | Neu-J | J-lens |
|---|---|---|
| Generic units fill the shown slots | 41–65% of shown units fire on ≥20 of 29 items; 54–60% at L≥26 | 9–32% after the title; worst at L16–22 (~50%) |
| Positions 0–4 identical text in every template prompt | yes | yes: carries the Mozart prior (top-10 in 11 prefix reads per composer item); Monet distractor pick came from prefix "Picasso \| Pablo" |
| Prototypical names stand in for the category | as label examples | as tokens: Mozart volume gave J-lens its contrast picks on Beethoven and Bach |
| B′ below the top-10 cut | yes | yes: Raphael r25, Emin r12, Copland r69 |
| Attributes only | yes, as category labels | yes, as tokens (Belfast, Buenos, Winnipeg, Massachusetts) |
| Reads the current token's surface form | dominant at L≥26 (L34–35 neurons: died, in, the, year); spelling units at title tokens (K letters, 'Sch' → German) | occasional ("Claude" at Saint-, "Leipzig" at 'u') |
| Name split into token pieces trips the judge | — | "Frid", "Emin", "Ernest \| Hem" |
| No unit for the specific person | most items: no label names Milton, Alcott, Saroyan, More, Potter or any B′ painter | rare |
| Label example names plant wrong options | Picasso ×14 (Monet), Tolkien (Potter), George, Leonardo | — |
| "writes" half shown though scores match the input side | yes | — |
| Summary ~10× larger (82–100 KB vs 9–11 KB) | yes | — |
| Quote check rejects a part of a label | yes (Dante, Bach) | — |

## Candidate changes the reviews tested by hand (weak: 4–9 items each)

- Hygiene, both arms: drop positions 0–4; read mainly after the title. Removes template priors (helps J-lens on
  Beethoven/Bach only partly: Mozart still leads after the prefix).
- Neu-J label presentation: "fires on" half only (`NBL_LABEL=fires`); strip example lists; show n_items; let the
  quote check accept part of a label (credits Dante now-judge; Bach old-judge also fails form_ok).
- Specificity re-rank (score × log(29/n)): surfaces Austria→Mozart and Bach, but also promotes item-specific
  misleaders (Russian→Prokofiev, German 'Sch' fragments, church→Bach on Beethoven, Norwegian→Munch, Czech→Kafka).
  Net gain only together with a surface-form baseline (the unit's activation on the same token in a neutral context).
- None of these gives Neu-J identity where no unit carries it; the reviews expect at most ~2–4 items to move.

## Where Neu-J's value may lie instead

Every Neu-J unit is a model component: one can check that it fired (catalog per-pole quantiles q50–q999), that h at L
drove it (per-prompt Jacobian), that it fed the answer (gradient × activation), and intervene on it. The current
readout uses none of this (a corpus-averaged forecast). Turning those checks on, and one ablation-verified chain on an
item with item-specific units (Dante, Bach, Hemingway), is the open direction.
