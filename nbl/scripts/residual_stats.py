"""Per-layer mean of the residual stream (block outputs, WorkspaceBench's layer convention) over a text corpus,
skipping the first 16 positions (attention sinks, as the lens fits do). Used by NBL_STATS to centre h before
scoring, which keeps atoms that align with the mean residual from topping every cell.

    python scripts/residual_stats.py --corpus data/corpus/dclm.jsonl --docs 500 --out stats.pt
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--corpus", required=True, help="a lens corpus JSONL, read as the Neuron Lens fits read it")
    ap.add_argument("--layers", default="11,14,16,18,20,22,25,27,29,32,34")
    ap.add_argument("--docs", type=int, default=500)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--skip-first", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    sums = {L: torch.zeros(model.config.hidden_size, dtype=torch.float64) for L in layers}
    n = 0
    grab = {}
    hooks = [model.model.layers[L].register_forward_hook(
        lambda m, i, o, L=L: grab.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0])) for L in layers]
    from pathlib import Path
    from neuron_lens.corpus import lens_docs
    with torch.no_grad():
        for row in lens_docs(Path(a.corpus), tok, a.docs, a.seq_len, min_len=a.skip_first + 2):
            ids = torch.tensor([row])
            model(ids.to("cuda"))
            for L in layers:
                sums[L] += grab[L][a.skip_first:].double().sum(0).cpu()
            n += ids.shape[1] - a.skip_first
    for h in hooks:
        h.remove()
    torch.save({"mean": {L: (s / n).float() for L, s in sums.items()}, "positions": n, "docs": a.docs}, a.out)
    print(f"{n} positions -> {a.out}")


if __name__ == "__main__":
    main()
