| family | metric | value | 95% CI | n | chance | judge | pinned | complete |
|---|---|---|---|---|---|---|---|---|
| multilingual_st † | pass_rate | 0.300 | [0.000, 0.600] | 10 (0 undecided) | — (no analytic floor for the MC content role (1/5) AND the content units: every unit in the digest's evidence, its pinned raw lines left out (the pooled conjunction across all layers, plan 0020) OR every unit within one read layer on the raw samples, each supported by at least 2 samples of that layer or one sample that states it as the answer (a content form in a prose sample, never a top-k token) AND the language leg (at least one raw sample of the read window names the language in a naming context, or a top-k token is the language's bare English name and no other language is named by as many tokens); the measured floors are the lucky-guessing and prompt-only baselines) | claude-opus-5-5 | yes | no |
| **macro** | pass_rate | — | — | 0 families | — | — | — | excluded: multilingual_st (incomplete) |

Not in macro:
- multilingual_st: incomplete

† summarize-then-judge (one judged summary per item; the default since plan 0024). Its prompt-only floor is the summary-mode one, drawn only beside a row with the same summary instrument and digest settings, as is the logit-lens L63 floor (plan 0071, the logit-lens floor plan; registered-bank rows only); its lucky-guessing floor is the per-item one.
