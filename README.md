# NeurJ lens: reading a model through its own labelled neurons

AI Alignment Hackathon in Brazil (December 2026), Track 7: Neglected approaches. Model: Qwen3-8B.

- **Video (2:58):** [video/neurj-final.mp4](video/neurj-final.mp4)
- **Write-up (2 pages):** [writeup/neurj-writeup.pdf](writeup/neurj-writeup.pdf)

## The idea

Token lenses (logit lens, Jacobian lens) read a hidden state only as the next token it would become. Nothing in the
run can confirm such a readout, and content the model uses and then drops stays out of view.

NeurJ keeps the Jacobian lens's corpus-averaged Jacobian, but aims it at every later layer instead of the output. There
it reads the MLP neurons through [Neuron Lens](https://github.com/stdlogits/neuron-lens)'s labels (884,736 labelled
neuron poles for Qwen3-8B, catalog `stdlogits/neuron-lens-qwen3`). Nothing is trained. Every line of a readout is a
unit with an activation, so it can be checked (did it fire?), ablated, and wired into a graph across tokens and layers.
The gated version shows a unit only where it actually fired above its catalog's 99.9th percentile.

## Results (details in the write-up and in `runs/`)

| | Right meaning | Names the language | Item pass (CI) |
| --- | --- | --- | --- |
| NeurJ, gated | 8/10 | 10/10 | 8/10 (0.5–1.0) |
| Jacobian lens (same Jacobian, read as tokens) | 7/10 | 3/10 | 3/10 (0.0–0.6) |

WorkspaceBench `multilingual_st`, 10 items, the bench's own pinned LLM judge.

- On meaning the two lenses are close. The gap is the language check, which NeurJ passes too easily: its labels also
  name wrong languages.
- Firing is not relevance. On the German example, 3 of the top 10 units never fired.
- One causal check: ablating four "far" units moves logit("le") − logit("cer") by −9.62, against +0.46 ± 0.38 for
  random fired units ([runs/ablation-cerca](runs/ablation-cerca/RESULTS.md)).
- A negative result: on `wrong_intermediate` NeurJ passes 0/29, because the labels name categories, not individual
  bridge entities ([runs/wi-centred/REVIEW.md](runs/wi-centred/REVIEW.md)).
- The attribution graph in the video is proposed. Its edges are not yet computed or tested.

## What's here

| Path | What it is |
| --- | --- |
| `nbl/nbl/` | The lens: `core.py` (transport and readout, pure torch), `gate.py` (the firing gate), `nlio.py` (Neuron Lens fits and catalog), `wsb.py` (WorkspaceBench readout arms), `openrouter_judge.py` (the bench's judge through OpenRouter) |
| `nbl/scripts/` | `fit_pilot.sh` (Jacobian fits), `run_bench.sh` / `produce_arm.py` (bench readouts), `gated_pilot.py` / `gated_from_dump.py` (gated readouts), `judge_local.sh` (judging), `ablate_units.py` (the ablation), `census.py` (a weights-only side analysis) |
| `nbl/slurm/` | The cluster jobs. The paths are the cluster's, so edit them to run elsewhere. |
| `nbl/tests/` | Unit tests on synthetic data (need torch and pytest) |
| `nbl/README.md` | The design notes written before the runs (there the method is called the "neuron-basis lens") |
| `runs/` | One results note per run, with commands and spend. These are the lab notes behind every number above. |
| `writeup/` | The write-up PDF and its HTML source |
| `video/` | The final video and the source of its six animated clips, with the narration script (`SCRIPT.md`). Two screenshots of other people's paper titles used in clip 2 are left out. |

## Running it

You need a GPU box with a [Neuron Lens](https://github.com/stdlogits/neuron-lens) checkout and the Qwen3-8B catalog,
and a [WorkspaceBench](https://github.com/camilablank/workspace-bench) checkout. The order is `fit_pilot.sh` (fits),
then `run_bench.sh` or `gated_pilot.py` (readouts), then `judge_local.sh` (judging, needs an Anthropic or OpenRouter
key). Each script's header gives its inputs. The fits and readouts ran on an H200 cluster. The firing check, the
judging and the ablation ran on a laptop CPU in fp32. Judged runs cost $16.63.

Thanks to Zach for bringing up a similar (if not the same) idea over dinner.
