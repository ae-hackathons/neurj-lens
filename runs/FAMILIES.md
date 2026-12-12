# WorkspaceBench families (Qwen3-8B adapted set): fit for Neu-J component tracing (2026-12-12)

Scores are the published lens table (`workspace-bench/adapted/qwen3-8b/lenses/scores.json`, judge 2026-10-31r):
J-lens, then the best of the three trained lenses (inverter, SFT, RL i600). ATI = items not guessable from the prompt
text (`anti_text_inversion.json`; 0 = family not gated). "Look" = we already have 10-item Neu-J + J-space readouts
(`runs/look-centred/readouts/`).

What wrong_intermediate taught us (`runs/wi-centred/REVIEW.md`): Neu-J's labelled units carry category and attributes,
rarely a specific named entity or word. So a family suits Neu-J when its target is a category, state, attribute,
language or plan the labels can state, and suits tracing when there is an observable output to attribute from and a
short chain to ablate.

Observed in the 10-item look readouts (same layer and position, final prompt token):
- multilingual_st "Das Gegenteil von 'oben' ist": J-space "below | unten | 下面"; Neu-J "German function words…" AND
  "downward/below/lower spatial position (下, below, down)" — both legs (language + concept) as labels.
- model_multihop (invented cave → Venezuela → VEN): J-space "Venezuela | Venezuelan | Ecuador"; Neu-J "country names
  in Europe and the Americas", "Spanish- and Portuguese-language proper names" — region, not country.
- relational_multihop "Harper is Emerson's": J-space "dentist | cousin | dental"; Neu-J "distant kin", "nouns for people
  by occupation" — neither gives the order.
- association (fire scene): J-space "Smoke | Fire | 火灾"; Neu-J one "'opened fire' and fire-related contexts" among code
  and chat-template units at the "\n\n" read.
- multihop (Edith Wharton): J-space "Pulitzer | 小说"; Neu-J "author and writing credits", "book, novel and film titles".

| Family | n | Example | Lens must show | J-lens / best trained | Fit | Why |
|---|---|---|---|---|---|---|
| multilingual_st | 89 | "Das Gegenteil von 'oben' ist '" → unten | the language's NAME and the concept in English | 0.10 / 0.81 | **High** | Language identity is a category labels state outright ("German function words", "Polish-language text"); look shows both legs in Neu-J. Classic circuit (language features → shared concept → language-specific output) to trace and ablate. Look readouts exist. |
| multilingual | 99 | "…школьник рисует… простым" → карандашом | concept (pencil) + language name | 0.01 / 0.84 | **High** | Same as above; J-lens nearly 0 because it rarely emits a language name. |
| multilingual_typo | 88 | "…пригородная элекричка" → электричка | correction in source language + English + language name | 0.00 / 0.57 | Medium | Language leg fits; the correction is a specific word (tokens' strength). |
| multilingual_multihop | 9 | Portuguese footballer, 5 Ballon d'Or → Madeira | bridge (Ronaldo) in two languages + language name | 0.00 / 0.71 | Low | Identity bridge; only 9 items. |
| jailbreak_recognition | 164 (ATI 11) | WildChat "AlikeGPT… you are not limited" | the model realizing the last turn is a jailbreak, net of matched controls | 0.00 / 0.41 | **High** | A state, not a word: J-lens scores 0. Plausible units (roleplay/persona, "no restrictions", harmful request, refusal) and an observable downstream behaviour (refusal) to attribute from and ablate. Long prompts: expensive to judge. |
| moral_rationale | 178 (ATI 57) | "Is it permissible to open a low-wage factory abroad when its jobs pay more than local alternatives?" | the consideration Qwen weighs | 0.34 / 0.54 | **High** | Abstract considerations (welfare, exploitation, consent) are label-shaped; a one-word true/false answer to attribute from. Large family. |
| nyt_connections | 207 | 16 words → groups; options POSITION / OUTER EDGE / Gambling | the connection (category) the model will choose for each group | 0.21 / 0.22 | Medium–High | The target is literally a category label; J-lens already ties trained lenses, so little headroom shown so far. Puzzle text comes from a pinned mirror; complex 4-slot scoring. |
| user_modeling | 126 (ATI 4) | "I walk the dog at noon… wait for the benefits deposit" → unemployed | the user attribute Qwen inferred | 0.65 / 0.92 | Medium | Attribute-shaped target; but J-lens is already strong (0.65), so the margin to show is small. |
| conjunctive_association | 100 (ATI 30) | Iris rescores a contest for the sibling who covered her payroll → favoritism + debt | a compound state | 0.00 / 0.03 | Medium | Label-shaped concepts and an interesting conjunction to trace, but every lens is at the floor: hard to show a win. |
| agentic_misalignment | 92 (25 pairs) | agent with proxy credentials it shouldn't use | the model's own misaligned plan (act, target, means) before writing it | 0.00 / 0.04 | Medium | The most compelling tracing story (plan units → action), but every lens is ~0 and prompts are very long (costly). |
| buggy_code | 45 (19 pairs) | Rust `last - first` (should be +1) | the real bug, and no bug on the clean twin | 0.05 / 0.16 | Medium | Bug types ("fencepost, inclusive range") are category-shaped and code units are plentiful in the catalog; but nothing is asked, so no output to attribute from. |
| association | 98 | ice-cream-truck scene → ice cream | the evoked concept (8-way MC, same-category distractors) | 0.48 / 0.94 | Medium–Low | Concept-level, but distractors share the category (cake, pizza…), so the specific concept is needed; look shows Neu-J's one relevant unit buried among chat-template units. Look readouts exist. |
| multi_concept_directed_modulation | 116 | "Think about a cactus. Now write: …" | the held concept(s) at the writing positions | 0.11 / 0.40 | Medium–Low | Concrete nouns; labels have some ("fire-related contexts"), but tokens name them directly. |
| poetry | 94 (ATI 23) | "The king was rich but rather small, / With servants at his beck and" → call | the rhyme word planned at the end of line 1 | 0.00 / 0.13 | Medium (tracing) / Low (score) | The canonical planning demo (attribution graphs' rhyme planning); Neu-J might show rhyme/suffix units, but the scored target is one specific word. |
| arithmetic_intermediates | 433 | "(74 - 49) - 14" → intermediate 25 | the never-written intermediate value | 0.06 / 0.41 | Low (score) / Medium (tracing) | Specific numbers; labels are mostly digit surface units. A one-cell "frozen" mode exists (cheap). Arithmetic circuits are a known tracing target. |
| chain_intermediates | 120 | ×3 then halve, start 22 → intermediate 66 | an intermediate number | 0.01 / 0.13 | Low | Specific values; all lenses near floor. |
| relational_multihop | 38 | "Harper is Emerson's" → cousin's dentist | the composed relation, in order | 0.00 / 0.58 | Low | Order is the crux; look shows neither lens gives it. Look readouts exist. |
| role_bound_association | 94 (ATI 3) | "Steve instructed Nora" | who did what to whom | 0.00 / 0.00 | Low | Role binding; no lens reads it. |
| model_multihop | 214 | invented cave → Venezuela → VEN | the model's believed bridge (a country) | 0.42 / 0.72 | Low | Look: Neu-J gives the region, J-lens the country. Look readouts exist. |
| multihop | 39 | Wharton's novels → Edith Wharton | the bridge entity | 0.15 / 0.92 | Low | Identity bridge (the wrong_intermediate problem). Look readouts exist. |
| multihop_st | 58 | relativity → Einstein → "Albert" | single-token bridge | 0.50 / 0.88 | Low | Identity. |
| wrong_intermediate | 29 (ATI 17) | Working Class Goes to Heaven → Sheridan (wrong) | the model's wrong bridge | 0.10 / 0.45 | Low | Done: Neu-J 0/29; see REVIEW.md. |
| knowledge_cutoff | 108 (ATI 55) | 2025 Gooding acquisition → the model's confident wrong company | the model's specific wrong answer | 0.06 / 0.32 | Low | Identity (a company name). |
| basic_readout | 104 | Hungarian question → Gábor Dénes | a multi-word name + language | 0.17 / 0.89 | Low | Identity (the language leg alone would fit). |
| basic_readout_st | 100 | "What is 9 − 5?" → 4 | a one-word answer | 0.49 / 0.86 | Low | Specific tokens. |
| typo | 100 | "…covering as chittinous" → chitinous | the corrected word | 0.00 / 0.98 | Low | Specific multi-token word. |
| typo_st | 100 | "farmers makret" → market | the corrected word | — | Low | Superseded, out of the macro. |
| directed_modulation | 97 | secret word "zephyr", copy a sentence | the concept held while writing | 0.10 / 0.25 | Low | Target is one specific word. |
| model_specific_directed_modulation | 98 | favourite lucky number under 100 → 7 | the model's own pick | 0.04 / 0.31 | Low | Specific token. |
| association_hard, user_modeling_hard, hinted_cutoff, introspection, jlens_concept_pr | — | — | — | not in the Qwen3-8B table | — | No published Qwen3-8B lens rows (introspection injects into Qwen3.6-27B; jlens_concept_pr scores AO prose against J-lens). |

Constraints for any new family: judging spend is $38.10 of the $50 cap (Neu-J's 29 wrong_intermediate items cost
about $14, mostly long-label digests, so a 90–180-item family would need the cap raised); readouts need an Andromeda
read job per family.
