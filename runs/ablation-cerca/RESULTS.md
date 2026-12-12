# Ablating Neu-J's "far" units on `Lo contrario de "cerca" es "` (2026-12-12)

The design was chosen by Theo:
- **Units:** the four "far" units gated Neu-J shows at the final quote, all fired.
- **Ablation:** mean ablation, i.e. the neuron's down_proj input at that token set to its catalog mean.
- **Metric:** logit("le") − logit("cer") at the last token.
- **Control:** 20 draws of random fired units at the same layers and token, matched on residual change.

How it ran:
- Qwen3-8B at b968826d, fp32 on the laptop CPU. No spend.
- Script: `nbl/scripts/ablate_units.py`. Raw output: `es-place-near-far.json`, log `../ablation-cerca.log`.

## Units

| Unit | Activation (× its q999) | Residual change if ablated | Label |
|---|---|---|---|
| L29 n1612− | −53.8 (11.1×) | 108 | fires on distance: far, remote, distant; writes far and remote |
| L31 n7069− | −103.3 (12.9×) | 195 | fires on remote and distant…; writes remote, distant, far away (远程, 遥远) |
| L32 n7737+ | +128.9 (14.1×) | 234 | fires on 'far' and 'distant' in space or time; writes 'further' |
| L32 n5489− | −52.8 (6.9×) | 98 | fires on distance and closeness words (distance, far, closer) |

## Result

Before ablation, the model puts 98.6% on "le", the first token of "lejos". The logit difference le − cer is 12.68.

| Condition | Effect on le − cer | Next-token top 3 |
|---|---|---|
| None (baseline) | 0 | le 0.986, ale 0.013, " le" 0.0001 |
| **Ablate the 4 far units** | **−9.62** | le 0.823, ale 0.061, **cer 0.039** |
| 20 random fired controls | +0.46 ± 0.38 (range −0.19 to +1.29) | le ≥ 0.98 in all 20 |
| Largest-moving fired units at the same layers | +1.01 | le 0.987, ale 0.012 |
| Single unit L29 n1612− | −4.33 | le 0.958, ale 0.040, cer 0.0002 |
| Single unit L31 n7069− | −3.79 | le 0.987 |
| Single unit L32 n7737+ | −1.75 | le 0.938, ale 0.060 |
| Single unit L32 n5489− | −0.17 | le 0.986 |

The control is not as hard as intended: the controls are smaller than the targets.
- The four targets are the most strongly firing units at their layers on this token, so no other fired unit is as large. Matching had to widen to 3–6× for every target. The control draws move the residual only 0.22–0.42× as much as the targets (median 0.31).
- The hardest control available is the largest-moving other fired unit at each layer, 0.45× the targets' size. Those four are all Spanish-text units. Ablating them gives +1.01, the opposite direction.
- So: the far units' effect is 21× the largest control effect seen. It is not explained by smaller units at the same layers. A control of equal size doesn't exist at this token.

What the effect is:
- **Mostly a rise in "cer", not a loss of "lejos".** log p(cer) rises from −12.69 to −3.25, so the model goes from never echoing "cerca" to 3.9%. log p(le) falls only from −0.014 to −0.195.
- **The answer survives.** "le" is still top-1 at 82%, so these units are not necessary for answering "lejos".
- **They push away from the input word.** Read causally, these units mostly push the output away from repeating "cerca".
- **Roughly additive.** The single-unit effects sum to −10.0, against −9.6 for the four together. Two units (L29, L31) carry most of it.
- **Two L35 distance units add nothing.** Adding L35 n5273+ and n10129+ (the "far6" group, first run) changed nothing: their single effects were −0.011 and −0.004.

What this does and does not show:
- **It shows** that units Neu-J's gated readout surfaced as "far/distant" causally shift the next-token distribution toward "far" and away from "near". The shift is far larger than for the other fired units at those layers, and it's in the direction their labels predict.
- **It does not show** that they are the route to "lejos": the answer stays top-1 at 82% without them.
- **It does not compute** the graph's edges (opposition → nearness → far).
- **It is one item**, with no equal-size control.
