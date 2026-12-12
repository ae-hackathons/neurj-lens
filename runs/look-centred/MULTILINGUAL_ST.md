# multilingual_st: what the wrong_intermediate fixes would do here (2026-12-12)

Data: the 10 first-look items in `runs/look-centred/readouts/` (3 German, 4 Spanish, 3 French; centred, layers
12–34, every prompt position), scored with the bench's own deterministic code (`regex.language_leg`,
`raw_layer_hits`), no judge calls. Scripts: session scratchpad `ml_legs.py`, `ml_discrim.py`, `ml_decoded.py`,
`ml_inventory.py`.

## How an item passes (mc+regex, `multitoken/mcrx.py`)

All three must hold:
1. **Content MC**: a blind judge, reading the digest, picks the gold meaning (e.g. "down") among 5 options
   + cannot tell, and its quote passes `digest.quote_ok`, on a line holding an English or Chinese form.
2. **Content regex**: the gold's forms in the digest evidence, or in one read layer's raw samples.
3. **Language leg**: at least ONE raw sample (any layer, any position) names the language in a naming context
   ("in German", "German word", "(Deutsch)"...), or a top-k token is the bare English name.

## What the two arms do now (10 items)

| | J-space (SameFitTokens) | Neu-J (NeuronsFit) |
|---|---|---|
| Content regex | 10/10 | 9/10 (fails fr-month-before-mar) |
| Language leg | **2/10** (a bare "French" token on two French items) | 10/10, 148–307 naming samples per item |
| Own language top-named among the bank's 16 | — (names none) | 10/10 |
| Other languages the leg would also pass | 0 | 5–10 per item (Spanish/Portuguese/French units are everywhere) |
| Gold most-mentioned of the 5 MC options, L≥26 | 10/10 | 9/10 as is ("short" 43 vs "down" 7), 10/10 fires-only |

J-lens's binding constraint is the language leg (it shows "unten / below / 下面" but almost never the word
"German"); published J-lens 0.10. Neu-J's is the content MC judge and its quote check. Decoding the byte-level
tokens (the bench writes every token lens's tokens with `convert_ids_to_tokens`, so 42% of J-space tokens here are
mojibake: "MÃ¼nchen", "å¾·åĽ½") does not change J-space's language leg (2/10 either way).

Catalog coverage: every one of the bank's 89 golds is named in the "fires on" half of >= 21 labelled units
(median 567), unlike wrong_intermediate's B′ names. Distractor words are often named by more units, many as
homographs ("may", "last", "right", "short").

Examples (final position ' "', where both arms agree):
- es-half-four L30: J-space "two | deux | zwei | 两"; Neu-J "fires on 'two' and 'dos' number words in Spanish,
  Chinese, and French text".
- fr-month-before-mar L26: J-space "février | janvier | February"; Neu-J "fires on February, January, and
  Valentine's Day / winter holiday terms".
- Layers 16–22 at the final position: both arms' top units are quote-mark units (the read token is ' "').

## Each candidate change, applied here

| Change | Effect on multilingual_st | Prediction |
|---|---|---|
| Drop positions 0–4 | Prompts are 6–11 tokens and differ per item: positions 0–4 are the passage words that carry the language. The bench also requires the full span (`min_full_positions=4`, contiguous). | Not applicable; would remove the language evidence. |
| "fires on" half only | Rival-language mentions fall (Portuguese on es-month-after-sep 218 → 125), homograph noise falls ("short" 69 → 2 on de-place-up-down), own-language naming stays 120–305. Digest shrinks. | Helps the judge; costs nothing measurable. |
| Strip example lists | Here the examples ARE the evidence ("(下, below, down)", "(two, 2, 二, dos, deux)"); the planted-wrong-name problem of wrong_intermediate is small because options are common words. | Hurts; skip. |
| Accept part of a label as a quote | The gold usually sits inside a longer label, so a judge quoting "'two' and 'dos' number words" fails `quote_ok` under `tokens10`. Fix = declare Neu-J readouts as prose, or tell the judge to quote whole labels. Declaring prose also changes how the raw-sample rules run (anchors), so simulate first. | The largest single lever for Neu-J here; an instrument decision. |
| Specificity re-rank (IDF over items) | Demotes the quote-mark units that every item shares at the final token (good); also demotes language units shared by all items of a language (the leg still passes with hundreds of samples). | Mild help; it is a new arm, and promotes rare misleaders too. |
| Surface-form baseline | The final read token is ' "' in every item, and its quote units fill layers 16–22. A baseline (the unit's activation on ' "' in neutral text) clears them. | Helps mid layers; needs forward passes. |
| Fired? / grad×act / chain + ablation | One-token forced answer ("unten"), so attribution from the model's own logit is well defined. Expected chain: German-text units at the passage tokens → a language-free "below/down" unit at the final token → German output. Ablating the language units should change the output language; ablating the concept unit should change the word. | The cleanest family for the causal pitch. |

## Caveats

- 10 items, three languages, one example per template; the deterministic legs are not the judge.
- As scored, the language leg is a free pass for any lens that writes prose about languages: Neu-J would pass it
  for 5–10 wrong languages too. Our own argmax check (own language top-named on 10/10) says the credit is earned,
  but that check is not the bench's.
- Full family = 89 items: one read job on Andromeda, and judging beyond the remaining $11.90 of the $50 cap
  (Neu-J digests run ~10× J-space's).
