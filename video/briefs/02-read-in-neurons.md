# 02-read-in-neurons: Read in neurons (~28 s)

Heading: `READ IN NEURONS`. Message: neurons are mostly clean and fully labelled; NeurJ keeps J-lens's averaged
Jacobian but aims it at every later layer and reads that layer's labelled neurons. Nothing is trained.

Sources: the two post title screenshots in `assets/`; the Neuron Lens catalog `stdlogits/neuron-lens-qwen3/qwen3-8b`
(884,736 labelled poles = 36 layers × 12,288 neurons × 2 directions; labels written by Claude; blind check AUROC 0.82);
the project's Lens anatomy artifact (strip diagrams #3 J-lens and #6 NeurJ).

## Beats

### 1. `clean` (~6 s)
Script: "Recent work argues that neurons are already mostly clean: most do one job."
- The two title screenshots as cards (white, with the pack's shadow), arriving one after the other:
  `assets/title-cammarata-already-clean.png` (1420 × 532; "Neural Networks Are Already Clean", Nick Cammarata,
  Goodfire, Oct 2026) and `assets/title-anthropic-neuron-basis.png` (1568 × 712; "Returning to the Neuron Basis for
  Interpretability, Part 1", Anthropic, Nov 2026). Keep their aspect ratios; they can overlap slightly, offset, like
  two papers on a desk, but no rotation animation.

### 2. `catalog` (~8 s)
Script: "Neuron Lens labelled both directions of every neuron in Qwen3-8B: about 885 thousand labels."
- The screenshots move aside or fade.
- A number that counts up to **884,736** (mono), with "labelled neuron directions in Qwen3-8B" under it.
- One example label card: draw a `card` holding a layer `pill` "L31" and the label "fires on above, below, upper,
  lower" (no fired/forecast badge: this is the catalog, not a readout).
- Small, dim: "Neuron Lens · labels written by Claude · blind check AUROC 0.82".

### 3. `jlens` (~6 s)
Script: "The Jacobian lens carries a hidden state to the output and reads it as tokens."
- `strip` with `mode: "jlens"`, centred, `arcs` drawing in from 0 to 1. Label it "J-lens" in `second`, at left.
- Optionally a `tokenRow` of a few example tokens coming out of `norm · W_U` (e.g. "below", "unten", "下方"), small.

### 4. `neuj` (~9 s, last beat: hold still ≥ 4 s at the end)
Script: "NeurJ keeps the same averaged Jacobian, but aims it at every later layer and reads that layer's neurons.
Nothing is trained."
- Morph: the J-lens strip becomes the NeurJ strip in place (crossfade the strips; the blocks don't move). Label
  "NeurJ" in `accent`.
- Under the later layers, a few small label chips rise from the blocks (e.g. "opposition", "above, below",
  "German function words") to say "read in that layer's labelled neurons".
- A pill: "nothing trained".
