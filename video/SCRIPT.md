# NeurJ video: read-aloud script

**How to read it:** every line starts with ⏵: press **Space**, then read the line. That includes the very first line
(presenter mode opens paused on clip 1). Space at the end of a clip opens the next one and plays it, so the rule never
changes. Page Up goes back a beat.

**Recording:** all six clips are final. Clips 5 and 6 changed on 12-12 after the judge result: re-read them before
recording.

---

## 1 · The blind spot

⏵ This is the NeurJ lens: it reads a language model through its own labelled neurons. Thanks to Zach for bringing up a
similar (if not the same) idea over dinner.

⏵ Asked when the composer of the Great Mass in C minor died, Qwen3-8B silently picks the wrong composer, Beethoven.

⏵ The Jacobian lens shows Mozart in twenty-five readouts, and never the word Beethoven: only the fragment 'ethoven'.

⏵ A token lens reads a hidden state as the next token it would become. Anything else stays out of view.

---

## 2 · Read in neurons

⏵ Recent work argues that neurons are already mostly clean: most do one job.

⏵ Neuron Lens labelled both directions of every neuron in Qwen3-8B: about 885 thousand labels.

⏵ The Jacobian lens carries a hidden state to the output and reads it as tokens.

⏵ NeurJ keeps the same averaged Jacobian, but aims it at every later layer and reads that layer's neurons. Nothing is
trained.

---

## 3 · Checkable at every layer

⏵ A token forecast can only be checked at the output, where the hidden content is gone. A neuron has an activation at
every layer: did this unit fire, here?

⏵ Take 'the opposite of up', in German. The model answers 'unten': down.

⏵ NeurJ's top ten here mix German, up-and-down, and other languages. Against the run: seven fired, three never did.

⏵ Keep only units that fired, and the list refills. But firing isn't relevance: the Spanish and Polish units fired
too.

⏵ The Jacobian lens shows 'below', even 'unten', but only as a forecast nothing in the run can confirm.

---

## 4 · Wired into a graph

⏵ Because every line is a unit that really fired, lines at different tokens and layers become nodes: opposition on
'Gegenteil', up on 'oben', below and German right before 'unten'.

⏵ Edges at the same token come from the forecast itself, split by which earlier unit wrote it. Edges across tokens run
through attention and need this prompt's own gradients.

⏵ That's where a graph would help: keep only the units with a path to 'unten', and drop the Spanish and Polish ones.
We haven't computed it yet.

⏵ Tokens can't do this: they have no activation mid-network, and nothing reads one token readout and writes another.

⏵ A token lens can label a graph. It can't be one.

---

## 5 · Benchmark

⏵ WorkspaceBench tests prompts like this one: a lens passes only if it shows the meaning and names the language.

⏵ The Jacobian lens shows 'below' in three languages, and says German only early in the prompt, never at the answer.
NeurJ's labels say it, because a label describes where a neuron fires, not what comes next.

⏵ On the automatic checks, both show the meaning; NeurJ names the language ten times to three, but it names others
too. A win for the labels, not the transport.

⏵ On the bench's judge, NeurJ passes eight of ten, the Jacobian lens three. But the gap is the language check, which
NeurJ passes too easily: it names wrong languages too. Pruning by graph might help.

⏵ Our untested hypothesis: stopping at each layer, NeurJ can see content the model uses and drops before the output.
A truncated Jacobian lens is the control.

---

## 6 · Conclusion and limitations

⏵ So: NeurJ reads hidden states in units the model actually uses, so every readout can be checked against the run,
and wired into a graph.

⏵ Why it matters: Keenan's white-box RL rewards a model when its claims about its own internals check out. NeurJ
readouts are exactly such claims, checkable at every layer. And a model may know it's being tested or trained without
saying so; NeurJ could read that mid-network. Neither is tested yet.

⏵ It has real limits: it's only as good as its labels; choosing which active units to show is unsolved; the graph's
edges aren't computed or tested; and the evidence is just ten items.

⏵ Next: test the graph by ablating its units, and solve unit selection before scoring the full benchmark.

---

_27 lines, 630 words: about 4.2 min of speech; the clips with their pauses run about 5.2 min. Beat names and on-screen
details for each line are in `briefs/NN-*.md`._
