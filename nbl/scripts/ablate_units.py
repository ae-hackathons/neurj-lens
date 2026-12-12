"""Mean-ablate labelled MLP neurons at one token and compare the answer's logit difference against random fired units.

A unit is ``L:n+`` or ``L:n-`` (layer, neuron, pole). Ablating it sets that neuron's down_proj input at the chosen
token to its catalog mean (the ``mean`` column of ``neurons/acts/Lxx.parquet``; the same for both poles). Metric:
logit(good) - logit(bad) at the last token, e.g. "le" (of "lejos") minus "cer" (of "cerca", echoing the input).

Control, per unit group: ``--draws`` random groups of the same size. Each draw swaps every target unit for a neuron at
the same layer and token that also fired (pole activation >= its catalog q999, floored at 0.05, as the gate does) and
whose ablation moves the residual by a similar amount: ``|act - mean| * ||W_down[:, n]||`` within a factor of
``--match`` of the target's (widened x2, then x4, if fewer than 5 candidates). Strongly firing targets can outsize
every candidate, so the report gives each draw's total size relative to the targets', plus one harder control: per
target, the fired neuron at its layer whose ablation moves the residual most. Neurons whose fired pole's label matches
``--exclude-re`` are left out of the control pool, so the null is not made of the same concept.

    uv run -q --no-project --with torch --with transformers --with safetensors --with pandas --with pyarrow \
      python nbl/scripts/ablate_units.py --items items.json --item es-place-near-far --catalog CATALOG \
      --group far4=29:1612-,31:7069-,32:7737+,32:5489- --good le --bad cer --out runs/ablation-cerca
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
F = 12288
FLOOR = 0.05


def parse_units(s):
    out = []
    for u in s.split(","):
        layer, n = u.split(":")
        out.append((int(layer), int(n.rstrip("+-")), -1 if n.endswith("-") else 1))
    return out


def unit_name(u):
    return f"L{u[0]}:{u[1]}{'+' if u[2] > 0 else '-'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--group", action="append", required=True, help="name=L:n±,L:n±,...")
    ap.add_argument("--pos", type=int, default=-1, help="token index to ablate at (default: last)")
    ap.add_argument("--good", required=True)
    ap.add_argument("--bad", required=True)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--match", type=float, default=1.5)
    ap.add_argument("--exclude-re", default=r"\bfar\b|distan|remote|remot|遠|远|距离|遥|lejos|further")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = json.load(open(a.items))
    ids = next(x for x in items if x["id"] == a.item)["ids"]
    pos = a.pos if a.pos >= 0 else len(ids) - 1
    groups = {}
    for g in a.group:
        name, spec = g.split("=", 1)
        groups[name] = parse_units(spec)
    layers = sorted({u[0] for us in groups.values() for u in us})

    tok = AutoTokenizer.from_pretrained(a.model, revision=REVISION)
    good, bad = (tok.encode(w, add_special_tokens=False) for w in (a.good, a.bad))
    if len(good) != 1 or len(bad) != 1:
        raise SystemExit(f"--good/--bad must be single tokens: {good} {bad}")
    good, bad = good[0], bad[0]

    cat = {}
    for lp in layers:
        t = pd.read_parquet(f"{a.catalog}/neurons/acts/L{lp:02d}.parquet", columns=["neuron", "pole", "q999", "mean"])
        if t.neuron.tolist() != list(range(F)) * 2 or t.pole.tolist() != [1] * F + [-1] * F:
            raise SystemExit(f"L{lp}: acts table not in (+ poles, - poles) neuron order")
        lab = pd.read_parquet(f"{a.catalog}/neurons/labels/L{lp:02d}.parquet", columns=["neuron", "pole", "fires", "writes"])
        labels = {(int(r.neuron), int(r.pole)): f"fires: {r.fires or ''} | writes: {r.writes or ''}"
                  for r in lab.itertuples(index=False)}
        cat[lp] = {
            "q999": {1: torch.tensor(t.q999.values[:F]).clamp(min=FLOOR), -1: torch.tensor(t.q999.values[F:]).clamp(min=FLOOR)},
            "mean": torch.tensor(t["mean"].values[:F], dtype=torch.float32),
            "labels": labels,
        }

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=REVISION, dtype=torch.float32).eval()
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    mlps = {lp: model.model.layers[lp].mlp.down_proj for lp in layers}
    wnorm = {lp: mlps[lp].weight.detach().norm(dim=0) for lp in layers}

    # baseline, recording each needed layer's down_proj input at the ablated token
    acts, specs = {}, None  # specs: per batch row, list of (layer, neuron)

    def hook(lp):
        def pre(mod, inp):
            x = inp[0]
            if specs is None:
                acts[lp] = x[0, pos].detach().clone()
                return None
            x = x.clone()
            for b, spec in enumerate(specs):
                for layer, n in spec:
                    if layer == lp:
                        x[b, pos, n] = cat[lp]["mean"][n]
            return (x,)
        return pre

    handles = [mlps[lp].register_forward_pre_hook(hook(lp)) for lp in layers]

    def readout(logits):
        lp = logits.float().log_softmax(-1)
        top = lp.topk(5)
        return {"diff": (logits[good] - logits[bad]).item(), "logp_good": lp[good].item(), "logp_bad": lp[bad].item(),
                "top5": [[tok.decode([i]), round(v.exp().item(), 4)] for v, i in zip(top.values, top.indices)]}

    with torch.no_grad():
        base = readout(model(torch.tensor([ids])).logits[0, -1])
    print(f"baseline: diff {base['diff']:.3f}  top5 {base['top5']}", flush=True)

    def run(rows):
        nonlocal specs
        out = []
        for i in range(0, len(rows), a.batch):
            specs = rows[i:i + a.batch]
            with torch.no_grad():
                lg = model(torch.tensor([ids] * len(specs))).logits[:, -1]
            out += [readout(lg[b]) for b in range(len(specs))]
        specs = None
        return out

    def info(u):
        lp, n, s = u
        act = acts[lp][n].item()
        return {"unit": unit_name(u), "act": round(act, 3), "mean": round(cat[lp]["mean"][n].item(), 3),
                "ratio_q999": round(s * act / cat[lp]["q999"][s][n].item(), 2),
                "resid_change": round(abs(act - cat[lp]["mean"][n].item()) * wnorm[lp][n].item(), 2),
                "label": cat[lp]["labels"].get((n, s), "?")}

    # control pools: fired neurons at the same layer and token, label not of the excluded concept
    rx = re.compile(a.exclude_re, re.I)
    fired = {}
    for lp in layers:
        x = acts[lp]
        size = (x - cat[lp]["mean"]).abs() * wnorm[lp]
        ok = []
        for s in (1, -1):
            for n in torch.nonzero(s * x >= cat[lp]["q999"][s]).flatten().tolist():
                if not rx.search(cat[lp]["labels"].get((n, s), "")):
                    ok.append((n, s, size[n].item()))
        fired[lp] = ok
        print(f"L{lp}: {len(ok)} fired neurons in the control pool at token {pos}", flush=True)

    rng = random.Random(a.seed)
    report = {"item": a.item, "ids": ids, "pos": pos, "token": tok.decode([ids[pos]]), "good": a.good, "bad": a.bad,
              "baseline": base, "revision": REVISION, "seed": a.seed, "match": a.match, "exclude_re": a.exclude_re,
              "groups": {}}
    for name, units in groups.items():
        targets = [info(u) for u in units]
        for t in targets:
            if t["ratio_q999"] < 1:
                print(f"warning: {t['unit']} did not fire here (ratio {t['ratio_q999']})", flush=True)
        draws, widened, size_ratio = [], [], []
        for _ in range(a.draws):
            used, row, size = {u[1] for u in units}, [], 0.0
            for u, t in zip(units, targets):
                for k in (a.match, a.match * 2, a.match * 4):
                    pool = [c for c in fired[u[0]] if c[0] not in used and t["resid_change"] / k <= c[2] <= t["resid_change"] * k]
                    if len(pool) >= 5:
                        break
                if k != a.match:
                    widened.append((t["unit"], k))
                c = rng.choice(pool)
                used.add(c[0])
                size += c[2]
                row.append((u[0], c[0], c[1]))
            draws.append(row)
            size_ratio.append(size / sum(t["resid_change"] for t in targets))
        # the hardest size control the pool allows: per target, the largest-moving fired neuron left at its layer
        used, largest = {u[1] for u in units}, []
        for u in units:
            c = max((c for c in fired[u[0]] if c[0] not in used), key=lambda c: c[2])
            used.add(c[0])
            largest.append((u[0], c[0], c[1], c[2]))
        print(f"{name}: running {2 + a.draws + len(units)} ablations", flush=True)
        t0 = time.time()
        res = run([[(u[0], u[1]) for u in units]] + [[(c[0], c[1]) for c in d] for d in draws]
                  + [[(u[0], u[1])] for u in units] + [[(c[0], c[1]) for c in largest]])
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
        grp, ctrl, singles, big = res[0], res[1:1 + a.draws], res[1 + a.draws:-1], res[-1]
        d0 = base["diff"]
        cd = [c["diff"] - d0 for c in ctrl]
        mu = sum(cd) / len(cd)
        sd = (sum((v - mu) ** 2 for v in cd) / max(len(cd) - 1, 1)) ** 0.5
        effect = grp["diff"] - d0
        report["groups"][name] = {
            "units": targets, "ablated": grp, "effect": effect,
            "control_effects": cd, "control_mean": mu, "control_sd": sd,
            "control_min": min(cd), "control_max": max(cd),
            "z": (effect - mu) / sd if sd > 0 else None,
            "frac_controls_as_large": sum(1 for v in cd if v <= effect) / len(cd),
            "control_units": [[unit_name(c) for c in d] for d in draws],
            "control_top1": [c["top5"][0] for c in ctrl],
            "widened": sorted(set(widened)),
            "control_size_ratio": size_ratio,
            "largest_control": {"units": [{"unit": unit_name(c[:3]), "resid_change": round(c[3], 2),
                                           "label": cat[c[0]]["labels"].get((c[1], c[2]), "?")} for c in largest],
                                "size_ratio": sum(c[3] for c in largest) / sum(t["resid_change"] for t in targets),
                                "effect": big["diff"] - d0, "top5": big["top5"]},
            "singles": [{"unit": t["unit"], "effect": s["diff"] - d0, "top5": s["top5"]} for t, s in zip(targets, singles)],
        }
        g = report["groups"][name]
        print(f"{name}: effect {effect:+.3f} vs control {mu:+.3f} ± {sd:.3f} (min {min(cd):+.3f}); "
              f"z {g['z']}; top5 {grp['top5']}", flush=True)
        print(f"{name}: control size / target size: median {sorted(size_ratio)[len(size_ratio) // 2]:.2f}; "
              f"largest-fired control (size ratio {g['largest_control']['size_ratio']:.2f}): "
              f"effect {g['largest_control']['effect']:+.3f}, top5 {big['top5']}", flush=True)
    for h in handles:
        h.remove()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.item}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"wrote {out / (a.item + '.json')}")


if __name__ == "__main__":
    main()
