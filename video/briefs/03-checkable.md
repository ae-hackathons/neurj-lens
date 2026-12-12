# 03-checkable: Checkable at every layer (~43 s)

Heading: `CHECKABLE AT EVERY LAYER`. Message: a token forecast can be checked only at the output; a neuron has its own
activation at every layer, so each NeurJ line can be checked against the run. On a real read, three of NeurJ's top
ten never fired. And firing isn't relevance: units for the wrong languages fired too (this sets up clip 4's pruning).

**Do not** present the "below" units as something NeurJ finds and J-lens misses: J-lens shows "below" and even
"unten" on this read. The point is verification.

The worked example is now the German item `de-place-up-down`. It replaced the Spanish cerca item everywhere in the
video: nothing about near/far, cerca or lejos may appear.

Sources: `runs/gated-local/diag/multilingual_st.jsonl` and `runs/gated-local/readouts/{NeuronsOnlyFit,GatedFit}/`
(item `de-place-up-down`, read layer 30, final position 10); J-lens tokens from
`runs/look-centred/readouts/SameFitTokens/multilingual_st.jsonl` (decoded from byte-level BPE);
`runs/gated-local/RESULTS.md` for the footnote. "Fired" means the unit's activation at this token reached its catalog
top-0.1% threshold (q999); the × number is activation / threshold (the 4th field of each `arms` entry in the diag).

## Beats

### 1. `checkpoints` (~11 s): keep as built
Script: "A token forecast can only be checked at the output, where the hidden content is gone. A neuron has an
activation at every layer: did this unit fire, here?"

### 2. `prompt` (~6 s)
Script: "Take 'the opposite of up', in German. The model answers 'unten': down."
- `promptRow` of the real tokens `Das` `Geg` `ente` `il` `von` `"` `ob` `en` `"` `ist` `"` with the last `"` marked
  accent → the model's answer **unten** ("down"). Small: "read: layer 30, at the final quote".

### 3. `check` (~9 s)
Script: "NeurJ's top ten here mix German, up-and-down, and other languages. Against the run: seven fired, three never
did."
- NeurJ's top 10 (NeuronsOnlyFit) as `unitCard`s, first `state: "forecast"`, then each resolves to fired (with its ×)
  or silent (struck out), top to bottom:

  | # | layer | label (shortened) | run |
  |---|---|---|---|
  | 1 | L35 | German function words before a noun | fired 5.1× |
  | 2 | L31 | directional words: above, below, upper, lower | fired 19.0× |
  | 3 | L35 | Spanish and French words in mixed text | fired 1.9× |
  | 4 | L31 | German prefixes and fragments (un-, ver-, durch, auf) | fired 33.7× |
  | 5 | L33 | German function words in German text | silent |
  | 6 | L35 | downward, below, lower (下, below, down) | fired 6.3× |
  | 7 | L35 | Polish and Slavic words | fired 4.0× |
  | 8 | L34 | 'below' and 'the following' (下面, underneath) | fired 8.5× |
  | 9 | L32 | noun-phrase boundaries in code and lists | silent |
  | 10 | L35 | German prepositions and name fragments | silent |

- Footnote (dim, ≥ 26 px): "Across 10 items, only 3.7–5.5 of NeurJ's top 10 units fired, per read layer."

### 4. `refill` (~9 s)
Script: "Keep only units that fired, and the list refills. But firing isn't relevance: the Spanish and Polish units
fired too."
- The 3 silent cards leave; the 7 fired ones close up; three more fired units arrive (`state: "fired"`), in this order
  after them:

  | layer | label (shortened) | run |
  |---|---|---|
  | L35 | German function words (und, oder, nicht, schon) | fired 9.1× |
  | L31 | foreign-language word fragments | fired 6.4× |
  | L34 | German, Dutch and French fragments (den, des, der) | fired 9.4× |

- On "Spanish and Polish": mark the two wrong-language cards (L35 Spanish and French, L35 Polish and Slavic), e.g.
  `highlight: 1` plus a small dim tag beside each: "fired, but relevant?". Legible, ≥ 26 px.

### 5. `jlens` (~8 s, last beat: hold still ≥ 4 s at the end)
Script: "The Jacobian lens shows 'below', even 'unten', but only as a forecast nothing in the run can confirm."
- J-lens's top 10 at the same read as a `tokenRow`: `below` `下方` `下面` `底部` `bottom` `向下` `_bottom` `.bottom`
  `unten` `下面是` (mark `below` and `unten`). Beside them a `checkMark` of kind "ask" and "forecast only". Beside the
  NeurJ list a "yes" mark and "checked against the run".
