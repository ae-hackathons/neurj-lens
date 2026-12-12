"""The gated Neu-J pilot without a GPU: the forecast from a bench run's read dump, the firing from a CPU forward pass.

scripts/gated_pilot.py's four readouts (NeuronsOnlyFit, GatedFit, GatedFitQ99, FiredOnly; see there), built from what
a NeuronsFit run already saved: its dump (``NBL_DUMP``: each read's top 256 atoms by forecast score, centred, before
any filter) and its atom key. The forecast pool is therefore those 256 atoms (neurons among them), not 4,000: a gated
read that finds 10 fired lines in it is the same read as with the larger pool (ranking is by forecast either way),
and a read that ends short is marked ``pool_limited`` in the diagnostics (more candidates could add lines).
FiredOnly needs no forecast and is exact. Firing is measured here: one fp32 forward pass of the subject per item.

    python scripts/gated_from_dump.py --items items.json --dump DIR --readouts NeuronsFit/multilingual_st.jsonl \
        --catalog CATALOG --out runs/gated-local
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nbl import gate  # noqa: E402
from nbl.wsb import label_text  # noqa: E402

REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ARMS = {"NeuronsOnlyFit": "nbl_neurons_only_fit_d256", "GatedFit": "nbl_gated_fit_d256",
        "GatedFitQ99": "nbl_gated_fit_q99_d256", "FiredOnly": "nbl_fired_only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="per item: id, ids, positions, indices, tokens, layers")
    ap.add_argument("--dump", required=True, help="the NeuronsFit dump dir: arm.atoms.pt, <family>.reads.pt")
    ap.add_argument("--readouts", required=True, help="that run's readouts file (its line order is the dump's)")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--family", default="multilingual_st")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    import pandas as pd

    t0 = time.time()
    items = {x["id"]: x for x in json.loads(Path(a.items).read_text())}
    atoms = torch.load(Path(a.dump) / "arm.atoms.pt", map_location="cpu", weights_only=False)
    reads = torch.load(Path(a.dump) / f"{a.family}.reads.pt", map_location="cpu", weights_only=False)
    env = atoms["env"]
    print("dump env:", {k: os.path.basename(v)[:60] for k, v in env.items() if k in ("NBL_STATS", "NBL_LABEL", "NBL_HEADS")})
    ident, mode = atoms["atoms"]["per_layer"], atoms["atoms"]["label"]
    rows = [json.loads(x) for x in Path(a.readouts).read_text().splitlines() if x.strip()]
    if len(rows) != len(reads["layer"]):
        raise SystemExit(f"{len(rows)} readout rows, {len(reads['layer'])} dumped reads")

    n_layers, f = 36, 12288
    two_f = 2 * f
    texts, Q = {}, {"q999": [], "q99": []}
    for lp in range(n_layers):
        lab = pd.read_parquet(f"{a.catalog}/neurons/labels/L{lp:02d}.parquet",
                              columns=["neuron", "pole", "fires", "writes"])
        tx = [""] * two_f
        for r in lab.itertuples(index=False):
            tx[int(r.neuron) + (0 if int(r.pole) > 0 else f)] = label_text(
                {"fires": r.fires or "", "writes": r.writes or ""}, mode)
        texts[lp] = tx
        t = pd.read_parquet(f"{a.catalog}/neurons/acts/L{lp:02d}.parquet", columns=["neuron", "pole", "q99", "q999"])
        if t.neuron.tolist() != list(range(f)) * 2 or t.pole.tolist() != [1] * f + [-1] * f:
            raise SystemExit(f"L{lp}: acts table not in (+ poles, - poles) neuron order")
        for k in Q:
            Q[k].append(torch.tensor(t[k].to_numpy(), dtype=torch.float32))
    Q = {k: torch.stack(v).clamp_min(a.floor) for k, v in Q.items()}
    flat_text = [t for lp in range(n_layers) for t in texts[lp]]  # column c = lp * 2f + row
    print(f"catalog read in {time.time() - t0:.0f}s", flush=True)

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=REVISION, dtype=torch.float32).eval()
    blocks = model.model.layers
    acts = {}
    hooks = [blocks[lp].mlp.down_proj.register_forward_pre_hook(
        lambda mod, x, lp=lp: acts.__setitem__(lp, x[0][0].detach().float())) for lp in range(n_layers)]
    U = {}
    fire = defaultdict(lambda: [0, 0])
    for iid, it in items.items():
        acts.clear()
        with torch.no_grad():
            model(torch.tensor([it["ids"]]), logits_to_keep=1)
        A = torch.stack([acts[lp] for lp in range(n_layers)], 1)  # [n_tok, n_layers, f]
        P = torch.cat([A, -A], -1)
        U[iid] = {k: (P / Q[k]).reshape(len(it["ids"]), -1) for k in Q}
        fired = U[iid]["q999"] >= 1
        fire["pos0"][0] += int(fired[0].sum())
        fire["pos0"][1] += fired.shape[1]
        fire["pos1+"][0] += int(fired[1:].sum())
        fire["pos1+"][1] += fired[1:].numel()
        print(f"{iid}: {len(it['ids'])} tokens", flush=True)
    for h in hooks:
        h.remove()
    del model
    print(f"forward passes done at {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    fh = {}
    for arm in ARMS:
        p = out / "readouts" / arm / f"{a.family}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        fh[arm] = p.open("w", encoding="utf-8")
    (out / "diag").mkdir(parents=True, exist_ok=True)
    dg = (out / "diag" / f"{a.family}.jsonl").open("w", encoding="utf-8")
    short, check_bad, check_n = defaultdict(int), 0, 0
    later = {L: torch.arange((L + 1) * two_f, n_layers * two_f) for L in sorted({r["layer"] for r in rows})}
    for n, r in enumerate(rows):
        L, it = r["layer"], items[r["id"]]
        if int(reads["layer"][n]) != L:
            raise SystemExit(f"read {n}: dump layer {int(reads['layer'][n])}, readout layer {L}")
        j = dict(zip(it["positions"], it["indices"]))[r["pos"]]
        ids, sc = reads["ids"][n], reads["scores"][n]
        keep = ids >= 0
        ids, sc = ids[keep].long(), sc[keep]
        idl = ident[L]
        kind, lay, row = idl["kind"][ids], idl["layer"][ids].long(), idl["row"][ids].long()
        neu = kind == 0
        col = lay[neu] * two_f + row[neu]
        s_n = sc[neu]
        r999, r99 = U[r["id"]]["q999"][j, col], U[r["id"]]["q99"][j, col]
        tx = [flat_text[c] for c in col.tolist()]
        order = list(range(len(tx)))  # already in forecast order
        # the readout's neuron lines must be among these atoms' labels (the same atoms, labels and order)
        neuron_lines = [t for t in r["tokens"] if not t.startswith(("attention ", "marks this token"))]
        check_n += len(neuron_lines)
        check_bad += sum(t not in set(tx) for t in neuron_lines)
        cand = later[L]
        ratio = U[r["id"]]["q999"][j, cand]
        fo = torch.nonzero(ratio >= 1).squeeze(1)
        fo = fo[torch.argsort(ratio[fo], descending=True, stable=True)]
        fo_cols = cand[fo].tolist()
        fired_tx = [flat_text[c] for c in fo_cols]
        picks = {"NeuronsOnlyFit": gate.lines(order, tx, a.k),
                 "GatedFit": gate.lines(order, tx, a.k, keep=(r999 >= 1).tolist()),
                 "GatedFitQ99": gate.lines(order, tx, a.k, keep=(r99 >= 1).tolist()),
                 "FiredOnly": gate.lines(range(len(fired_tx)), fired_tx, a.k)}
        diag = {"id": r["id"], "layer": L, "pos": r["pos"], "token": r["token"], "pool": len(tx),
                "pool_fired": int((r999 >= 1).sum()), "pool_fired_q99": int((r99 >= 1).sum()),
                "n_fired_later": len(fo_cols), "arms": {}}
        for arm, (toks, at) in picks.items():
            if arm == "FiredOnly":
                cs = [fo_cols[x] for x in at]
                lines = [[c // two_f, c % two_f, None, round(float(ratio[fo[x]]), 3)] for c, x in zip(cs, at)]
                scores = [x[3] for x in lines]
            else:
                lines = [[int(col[x]) // two_f, int(col[x]) % two_f, round(float(s_n[x]), 4), round(float(r999[x]), 3)]
                         for x in at]
                scores = [x[2] for x in lines]
            fh[arm].write(json.dumps({"id": r["id"], "layer": L, "pos": r["pos"], "token": r["token"],
                                      "tokens": toks, "scores": scores}, ensure_ascii=False) + "\n")
            diag["arms"][arm] = lines
            if len(toks) < a.k:
                short[arm] += 1
        diag["pool_limited"] = len(picks["GatedFit"][0]) < a.k
        diag["top_fired"] = sum(1 for x in diag["arms"]["NeuronsOnlyFit"] if x[3] >= 1)
        dg.write(json.dumps(diag, ensure_ascii=False) + "\n")
    for x in fh.values():
        x.close()
    dg.close()
    meta = json.loads(Path(a.readouts + ".meta.json").read_text())
    for arm, name in ARMS.items():
        m = dict(meta, reader=name, arm=name)
        (out / "readouts" / arm / f"{a.family}.jsonl.meta.json").write_text(json.dumps(m, indent=1))
    for k, (num, den) in fire.items():
        print(f"fired at q999, {k}: {num / max(den, 1):.5f} of (token, pole) pairs (catalog: 0.001 by definition)")
    print(f"readout neuron lines found among the dump's atoms: {check_n - check_bad}/{check_n}")
    print("reads with fewer than", a.k, "lines:", {arm: f"{short[arm]}/{len(rows)}" for arm in ARMS})
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
