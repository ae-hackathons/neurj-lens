# neu-j-lens: brief for clip builders

Paths:
- `<plugin>` = `/Users/theosechopoulos/.claude/plugins/cache/matinee/matinee/0.5.2`
- `<py>` = `/Users/theosechopoulos/.claude/plugins/data/matinee-matinee/venv/bin/python`
- `<project>` = `/Users/theosechopoulos/Development/aestudio/rsi-hackathon/neu-j-lens/video`

Every clip builder reads this file, then its own brief in `briefs/NN-slug.md`, before starting.

## Project

A 3-minute hackathon video for interpretability researchers. They know logit lenses, the Jacobian lens (J-lens),
MLP neurons and attribution graphs. The one thing to remember: **NeurJ reads a hidden state in labelled neurons, and a
neuron can be checked against the model's own run at every layer, so NeurJ's readouts can be verified and wired into a
graph; a token lens's can't.**

It is voiced by a **recorded voiceover**: Theo reads the script lines in each clip's brief, and later retimes beats to
his reading in the studio ("Record take"). Time each beat for the script at about 2.5 words per second, plus about 1 s
of settled hold at the end. Place each cue where its words would fall at that pace. There is no `narration.json`.

The six clips play back to back as one video. Each clip ends on a still frame.

## Order

1. `01-blind-spot` (~24 s): a token lens reads a hidden state as the next token, so content that never becomes a next
   token stays out of view.
2. `02-read-in-neurons` (~28 s): neurons are mostly clean and fully labelled; NeurJ aims J-lens's averaged Jacobian at
   every later layer and reads that layer's labelled neurons.
3. `03-checkable` (~43 s): a token forecast can be checked only at the output; a neuron can be checked at every layer;
   on the German up/down read, three of NeurJ's top ten never fired, and firing isn't relevance.
4. `04-graph` (~52 s): the central argument: checked units are nodes, same-token edges come from the forecast, a graph
   could prune units with no path to the answer; nothing computed or tested yet; tokens can't be a graph.
5. `05-benchmark` (~62 s): on WorkspaceBench multilingual_st, NeurJ names the language and J-lens doesn't (a label
   win); the judge passes none (half-label quotes, plus NeurJ's surplus); the transport claim is a hypothesis.
6. `06-limits` (~30 s): conclusion, limitations, and what's next.

## Style

- The style pack is `paper` (see "Style packs" in `<plugin>/reference/guide.md`): cream background, near-black text,
  orange-red accent, Host Grotesk and Geist Mono. Take every color from `KIT.colors` by role and never write a hex
  color into a clip: `text` for text, `dim` for secondary text, `surface` and `border` for cards, `track` for empty bars.
- **`accent` means NeurJ: neurons, labels, and anything checked against the run ("fired").** **`second` means J-lens:
  tokens and token forecasts.** Use them for nothing else. Use `accentSoft` and `secondSoft` for fills.
- Text uses `KIT.fonts.sans`; tokens, prompts, layer names and numbers-as-data use `KIT.fonts.mono`.
- Text under 32 px is never in `accent` or `grey`; use `text` or `dim`.
- Headlines at least 48 px, labels at least 26 px, generous empty space. Keep the heading band above y = 100 clear.
- Motion explains: things travel, draw, fill and count up, eased over 300 to 800 ms. Nothing spins or bounces.
- Words on screen support the voice and don't compete with it: a few key words, a number, a short quote. Never a
  paragraph. Two to four cues per beat. A number or key phrase holds for at least 2 s after it lands.
- Paired statistics share one scale.
- Every number, token and label comes from the clip's brief, which names its source. Don't invent data. Labels may be
  shortened only as the brief shows.
- Show, don't list: when a brief gives a list of points, prefer a diagram or a sequence of reveals over a bullet list.

## Engine and assets

The engine (`/_engine/kit.js`, which the studio serves) provides `KIT.mount`, which turns the beat table into the
preview, the cue editor, and the frames that exports capture. Its helpers are listed with their arguments under
"Drawing helpers" in `<plugin>/reference/guide.md`: `text`, `lines`, `typed`, `speech`, `card`, `pill`, `bar`, and
`toggle` draw, and each takes one options object; `progress`, `lerp`, `clamp`, `mix`, `easeOut`, and `easeInOut`
compute, from positional arguments; `uniqueId` names clip paths and gradients; `KIT.colors`, `KIT.fonts`, and
`KIT.style` hold the style pack's palette, type, and card shape. Draw panels with `card`, labels and tags with `pill`,
shares and progress with `bar`, rather than drawing those shapes by hand. A clip with no `heading` draws no heading
and no beat label. Use these rather than writing your own. Read the guide's "Clips", "Drawing helpers" and "Camera"
sections before starting.

The project's assets are in `assets/assets.js` , registered with `KIT.addAssets` and read from `KIT.assets`. Read their doc comments in
`assets/assets.js` for every option. The asset sheets `assets/01-lens-strips.html` and `assets/02-readout-pieces.html`
show them; their stills are in `assets/stills/`.

- `strip`: the layer-strip diagram from the project's Lens anatomy artifact (12 blocks for Qwen3-8B's 36 layers, the
  tapped vector h at L12, the lens's arcs). `mode: "jlens"` draws one arc to the last layer, then `norm · W_U` and
  "tokens"; `mode: "neuj"` draws an arc to every later layer and greys `norm · W_U` as "never used". `arcs` (0–1)
  draws the arcs in; `checks` (0–1) brings in checkpoint marks (J-lens: one, at the output; NeurJ: one under every
  later layer) of kind `checkKind`. About 1250 × 300 px at scale 1; the arcs and caption rise up to 230 px above `y`.
- `checkMark`: a round mark: `"yes"` (accent, a tick: fired / checked), `"no"` (a cross: silent), `"ask"` (dashed
  second-color circle with "?": cannot be checked).
- `unitCard`: one NeurJ readout line as a card: a layer pill, the label (wraps to two lines), and a badge: `"fired"`
  with its act (e.g. 12.9×), `"silent"`, or `"forecast"`. `strike` (0–1) strikes a silent line out; `highlight` (0–1)
  borders it in the accent. `unitCardHeight` gives its height for stacking.
- `tokenRow`: J-lens tokens as chips (second-color fill); a token `{ text, tone: "mark" }` is highlighted, `"faint"`
  is greyed. `reveal` (0–1) brings them in in order.
- `promptRow`, `promptRowWidth`: a prompt as boxed tokens, with `marks` on chosen positions ("accent" or "second").
- Images (for clip 2 only): `assets/title-cammarata-already-clean.png` (1420 × 532) and
  `assets/title-anthropic-neuron-basis.png` (1568 × 712), drawn with
  `<image href="../assets/NAME.png" x=… y=… width=… height=…/>` (verified to render in stills).

Use the assets rather than redrawing them. Draw a prop that only your clip uses inside your clip. If you think a new
shared asset is needed, draw it in your clip and say so in your report; do not edit `assets.js`, because other clips
depend on it.

## Deliverable

In `<project>/<NN-slug>/`:

1. Write `index.html`, following the structure of `<plugin>/template/01-hello/index.html` (the "Clips" section of
   `<plugin>/reference/guide.md` explains it):
   - `BEATS` at the top holds each beat's `id`, `duration`, and `label`, one beat per line.
   - `CUES` directly under it holds every cue time, keyed by beat and named in kebab-case (`"host-in"`, quoted, read as
     `cues["host-in"]`), in seconds from the beat's start, each a plain number. Beat code reads cue times only from
     `CUES`, so that the studio's timeline can move them. A parameter that is not a cue (a stagger, a gap) gets a name
     starting with an underscore, so that the timeline leaves it out.
   - `KIT.mount({ heading, beats: BEATS, cues: CUES, draw })` draws each beat from `time` and `context`, which holds
     `clipTime`, `clock`, `beat`, `beatIndex`, `previousBeat`, and `duration`.
   - The `<title>` is the clip's name as the studio lists it.
   - Each beat is one thing the voiceover says (the brief gives each beat's script line). Put the script line in a
     comment above the beat's draw function.
   - Every beat ends on a settled frame, with every entrance and move finished. Drive choreography from `time`, and
     idle motion (if any; this project needs almost none) from `context.clock`.
   - The last beat ends on a fully still frame of at least 4 s.
   - Things that carry across beats (a diagram that stays while new parts arrive) must sit in the same place at the
     end of one beat and the start of the next.
2. Check that the studio parses the clip: `<py> <plugin>/engine/render.py <project>/<NN-slug> --check`. Fix any error,
   and write any cue printed as "not a number literal" as a number.
3. Check the clip with stills, never with a full export:
   `<py> <plugin>/engine/render.py <project>/<NN-slug> --stills <t1> <t2> …`, then tile them:
   `ffmpeg -y -pattern_type glob -i '<project>/<NN-slug>/stills/t*.png' -vf "scale=640:360,tile=3x3"
   '<project>/<NN-slug>/stills/sheet-%02d.png'`. Each run replaces the earlier stills. Take a still in the middle of
   every beat and just before the end of every beat, and look at every contact sheet (and at full-size stills where
   text is small). Fix overlaps, overflow, text under 26 px, anything at the frame edge, empty frames, CJK glyphs that
   don't render, and anything that breaks this brief. To judge an overlap, add `--crop <x> <y> <w> <h>`.
4. If something carries across beats, run `<py> <plugin>/engine/render.py <project>/<NN-slug> --seams` and fix every
   jump that the story does not intend.

Do not post, upload, or commit anything. Do not touch other clips, `assets/`, or the studio (it is already running).

## Report

Report in under 15 lines: the beats with their start times and the clip's total length, anything you could not
verify, anything in the brief you had to change and why, and any shared asset you think the project needs.
