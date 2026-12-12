"""The gated Neu-J pilot: the forecast kept only where the forecast unit actually fired (nbl.gate).

One atom build (neurons only: the catalog has no per-head firing statistics) and, per item, one forward pass that
records every layer's SwiGLU activations at every position. Each read (item, read layer L, position t) then gives
four readouts, all from the same atoms, labels and centring as NeuronsFit:

  NeuronsOnlyFit   the forecast, ungated: atoms ranked by atom·(h−μ_L), deduplicated by label, 10 lines
  GatedFit         the forecast's top --pool atoms, keeping only poles that fired at t at their own layer l′:
                   s·act ≥ the pole's catalog q999 (its top 0.1% over the labelling corpus)
  GatedFitQ99      the same at q99 (the threshold's sensitivity)
  FiredOnly        no forecast: every labelled pole of a layer after L, ranked by s·act / q999, gated at 1
                   (the control: if GatedFit ≈ FiredOnly, the Jacobian adds nothing)

Writes <out>/readouts/<arm>/<family>.jsonl (+ sidecar) in the bench contract, and <out>/diag/<family>.jsonl: per
read, how many atoms fired, how many of the forecast pool did, and each arm's lines as (layer, row, forecast score,
act/q999). With --compare, checks the ungated scores against an earlier NeuronsFit readouts file (same centring).

    python scripts/gated_pilot.py --family multilingual_st --limit 10 --out out/bench/gated-pilot --store out/store
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch

REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ARMS = {"NeuronsOnlyFit": "nbl_neurons_only_fit", "GatedFit": "nbl_gated_fit",
        "GatedFitQ99": "nbl_gated_fit_q99", "FiredOnly": "nbl_fired_only"}


def thresholds(root: str, n_layers: int, f: int, floor: float) -> dict[str, torch.Tensor]:
    """``{"q999": [n_layers, 2f], "q99": ...}``: each pole's catalog quantile, + poles then - poles, at least floor."""
    import pandas as pd
    out = {"q999": [], "q99": []}
    for lp in range(n_layers):
        t = pd.read_parquet(f"{root}/neurons/acts/L{lp:02d}.parquet", columns=["neuron", "pole", "q99", "q999"])
        want_n = list(range(f)) * 2
        if t.neuron.tolist() != want_n or t.pole.tolist() != [1] * f + [-1] * f:
            raise SystemExit(f"L{lp}: acts table not in (+ poles, - poles) neuron order")
        for k in out:
            out[k].append(torch.tensor(t[k].to_numpy(), dtype=torch.float32))
    return {k: torch.stack(v).clamp_min(floor) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="multilingual_st")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--pool", type=int, default=4000, help="forecast candidates the gate filters")
    ap.add_argument("--floor", type=float, default=0.05, help="lowest threshold (a pole whose q99 is ~0 or below)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--compare", default="", help="an earlier NeuronsFit readouts file of the same items")
    a = ap.parse_args()

    from wsbench import readplan
    from wsbench import reads as reads_mod
    from wsbench.cli import _raise_fd_limit
    from wsbench.produce import Producer
    from wsbench.produce import store as st
    from wsbench.produce.methods import Readout
    from wsbench.produce.producer import Row
    from wsbench.readouts import sidecar_path, write_sidecar

    from nbl import gate, nlio

    _raise_fd_limit()
    os.environ.pop("NBL_DUMP", None)
    if not os.environ.get("NBL_STATS"):
        raise SystemExit("NBL_STATS unset: the pilot compares with the centred readouts")
    t0 = time.time()
    p = Producer.load(a.model, "nbl.wsb:NeuronsOnlyFit", device="cuda", dtype="float32", revision=REVISION,
                      store=st.Store(Path(a.store), REVISION, "fp32"), pull=None)
    m, be = p.method, p.backend
    tok, dev, blocks = be.tokenizer, be.device, be.blocks
    n_layers, f = len(blocks), blocks[0].mlp.down_proj.in_features
    two_f = 2 * f
    print(f"model and atoms in {time.time() - t0:.0f}s; read layers {m.layers}; "
          f"atoms {[len(m._text[L]) for L in m.layers]}", flush=True)
    Q = {k: v.to(dev) for k, v in thresholds(os.environ.get("NBL_CATALOG", nlio.CATALOG), n_layers, f, a.floor).items()}
    for k, v in Q.items():
        print(f"{k}: median {v.median():.3f}, at the floor {(v <= a.floor).sum().item()} poles", flush=True)
    cols = {L: gate.flat_index(m._ident[L]["layer"], m._ident[L]["row"], range(n_layers), two_f).to(dev)
            for L in m.layers}
    for L in m.layers:
        assert (m._ident[L]["kind"] == 0).all(), "neurons only"

    acts, resid = {}, {}
    hooks = [blocks[lp].mlp.down_proj.register_forward_pre_hook(
        lambda mod, x, lp=lp: acts.__setitem__(lp, x[0][0].detach().float())) for lp in range(n_layers)]
    hooks += [blocks[L].register_forward_hook(
        lambda mod, x, out, L=L: resid.__setitem__(L, (out[0] if isinstance(out, tuple) else out)[0].detach().float()))
        for L in m.layers]

    specs = readplan.plan(a.family)[: a.limit or None]
    cells, counts = st.cells_for(p.store, a.family, specs, tok, pull=None, backend=be)
    print(f"{len(specs)} items, {len(cells)} cells ({counts.store} from the store, {counts.captured} captured)",
          flush=True)
    by_item = defaultdict(list)
    for c in cells:
        by_item[c.id].append(c)

    out = Path(a.out)
    files = {arm: out / "readouts" / arm / f"{a.family}.jsonl" for arm in ARMS}
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        sidecar_path(path).unlink(missing_ok=True)
    (out / "diag").mkdir(parents=True, exist_ok=True)
    fh = {arm: path.open("w", encoding="utf-8") for arm, path in files.items()}
    dg = (out / "diag" / f"{a.family}.jsonl").open("w", encoding="utf-8")
    fire_rate = defaultdict(lambda: [0, 0])  # (position 0 or later) -> [fired poles, poles], q999, every layer
    resid_err = 0.0
    short = defaultdict(int)

    for spec in specs:
        loc = st.locate(spec, tok)
        index = dict(zip(loc.positions, loc.indices))
        acts.clear()
        resid.clear()
        with torch.no_grad():
            be.model(torch.tensor([loc.ids], device=dev), logits_to_keep=1)
        A = torch.stack([acts[lp] for lp in range(n_layers)], 1)          # [n_tok, n_layers, f]
        P = torch.cat([A, -A], -1)                                         # pole activations, + then -
        U999 = (P / Q["q999"]).reshape(len(loc.ids), -1)                  # [n_tok, n_layers * 2f]
        U99 = (P / Q["q99"]).reshape(len(loc.ids), -1)
        fired = (U999 >= 1).float()
        fire_rate["pos0"][0] += fired[0].sum().item()
        fire_rate["pos0"][1] += fired.shape[1]
        fire_rate["pos1+"][0] += fired[1:].sum().item()
        fire_rate["pos1+"][1] += fired[1:].numel()
        for c in sorted(by_item[spec.id], key=lambda c: (c.layer, c.pos)):
            L, j = c.layer, index[c.pos]
            resid_err = max(resid_err, ((resid[L][j].cpu() - c.h.float()).abs().max() / c.h.float().abs().max()).item())
            texts = m._text[L]
            s = m._scores(c.h.float(), L)
            r999, r99 = U999[j, cols[L]], U99[j, cols[L]]
            i = torch.topk(s, min(a.pool, len(s))).indices
            picks = gate.picks(s, r999, r99, texts, a.pool, a.k)
            diag = {"id": c.id, "layer": L, "pos": c.pos, "token": c.token, "n_atoms": len(s),
                    "n_fired": int((r999 >= 1).sum()), "n_fired_q99": int((r99 >= 1).sum()),
                    "pool_fired": int((r999[i] >= 1).sum()), "pool_fired_q99": int((r99[i] >= 1).sum()), "arms": {}}
            for arm, (toks, ids) in picks.items():
                idt = torch.tensor(ids, dtype=torch.long, device=s.device)
                sc = (r999 if arm == "FiredOnly" else s)[idt].float().tolist() if ids else []
                fh[arm].write(json.dumps(Row(c.id, L, c.pos, c.token, Readout(tokens=toks, scores=[
                    round(x, 4) for x in sc])).contract(), ensure_ascii=False) + "\n")
                lay, row = m._ident[L]["layer"], m._ident[L]["row"]
                diag["arms"][arm] = [[int(lay[x]), int(row[x]), round(float(s[x]), 4), round(float(r999[x]), 3)]
                                     for x in ids]
                if len(toks) < a.k:
                    short[arm] += 1
            diag["top_fired"] = sum(1 for x in diag["arms"]["NeuronsOnlyFit"] if x[3] >= 1)
            dg.write(json.dumps(diag, ensure_ascii=False) + "\n")
        print(f"{spec.id}: {len(loc.ids)} tokens, {len(by_item[spec.id])} reads", flush=True)
    for h in hooks:
        h.remove()
    for x in fh.values():
        x.close()
    dg.close()
    layers = sorted({x for s in specs for x in s.layers})
    for arm, path in files.items():
        write_sidecar(path, reads=reads_mod.READS, sampling="tokens10", reader=ARMS[arm], arm=ARMS[arm],
                      layers=layers, plan_sha=reads_mod.plan_sha(a.family))
    n_reads = len(cells)
    print(f"residuals vs store: max relative error {resid_err:.2e}")
    for k, (num, den) in fire_rate.items():
        print(f"fired at q999, {k}: {num / max(den, 1):.5f} of (token, pole) pairs (catalog: 0.001 by definition)")
    print("reads with fewer than", a.k, "lines:", {arm: f"{short[arm]}/{n_reads}" for arm in ARMS})

    if a.compare:  # the ungated arm's scores against the earlier NeuronsFit readouts (head lines aside)
        old = {}
        for line in Path(a.compare).read_text().splitlines():
            r = json.loads(line)
            old[(r["id"], r["layer"], r["pos"])] = dict(zip(r["tokens"], r["scores"]))
        worst, n = 0.0, 0
        for line in files["NeuronsOnlyFit"].read_text().splitlines():
            r = json.loads(line)
            o = old.get((r["id"], r["layer"], r["pos"]), {})
            for t, v in zip(r["tokens"], r["scores"]):
                if t in o:
                    worst, n = max(worst, abs(o[t] - v)), n + 1
        print(f"compare with {a.compare}: {n} shared lines, max |score difference| {worst:.4f}")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
