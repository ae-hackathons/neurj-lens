"""The N-share census: how much of each neuron pole's write a neuron basis explains, against the token basis.

For the poles of block L (WorkspaceBench layer L), fit each unit write with at most ``--k`` nonnegative atoms
from several pools and compare with ``--n-random`` random unit directions fitted from the same pool (the
Anthropic neuron-basis post's J-share and its random bands, appendix A.1):

  tok_fit   rows of W_U diag(g_final) K_out[final]   J-share under the same S fit (RelP), the baseline
  tok_id    rows of W_U diag(g_final)                logit-lens share (identity transport)
  nb_fit    later poles' read rows pulled back through K_mid[l'], all l' > L together
  nb_id     the same read rows with no transport (identity), the free control
  nb_fit@l' (with --per-target) one later layer at a time: the trajectory
  hd_fit    later attention heads: each head's top --head-rank query directions (and key directions, per key head),
            both signs, pulled back through K_out to the block output its attention reads
  nbh_fit   neurons and heads together; hd_id and nbh_id without transport

With ``--queries``, also the post's attention-query alignment (appendix A.3) of each write, untransported
(the post's measure) and transported through K_out.

    python scripts/census.py --fit data/fits/s-qwen3-8b-L36-from15-dclm.pt --out out/census_L14
    python scripts/census.py --layer 14 --identity-only --out out/census_L14_id   # no fit needed
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nbl import core, nlio  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def neuron_pool(model, L, n_layers, K_mid, root, dev, targets=None):
    """``{l': atoms [2f, d] bf16}`` for later layers, pulled back through ``K_mid`` (None: identity)."""
    out = {}
    for lp in (targets or range(L + 1, n_layers)):
        w = nlio.mlp(model, lp)
        rows = core.pole_read_rows(w["gate"].to(dev), w["up"].to(dev), nlio.lobe(lp, root).to(dev))
        K = None if K_mid is None else K_mid[lp].to(dev)
        out[lp] = core.pull_back(rows, K).to(torch.bfloat16)
    return out


def head_pool(model, L, n_layers, K_out, dev, sides, r):
    """Unit atoms ``[M, d]`` bf16 for the attention of blocks L+1..n−1 and their keys ``"L<m>:q<h>"`` / ``"L<m>:k<g>"``.
    Block m's attention reads block m−1's output, so its atoms pull back through ``K_out[m−1]`` (identity at m−1 = L)."""
    atoms, keys = [], []
    for m in range(L + 1, n_layers):
        a = nlio.attention(model, m)
        K = None if (K_out is None or m - 1 == L) else K_out[m - 1].to(dev)
        for side, W, n in (("q", a["q"], a["H"]), ("k", a["k"], a["KV"])):
            if side not in sides:
                continue
            rows = core.signed(core.head_read_rows(W.to(dev), a["g"].to(dev), n, r))
            atoms.append(core.pull_back(rows, K).to(torch.bfloat16))
            keys += [f"L{m}:{side}{core.signed_unit(i, n, r)}" for i in range(rows.shape[0])]
    return torch.cat(atoms), keys


def pursue(A, X, k, batch):
    shares, idxs, coefs = [], [], []
    for s in range(0, len(X), batch):
        sh, ix, cf = core.nn_pursuit(A, X[s:s + batch], k=k)
        shares.append(sh.cpu()); idxs.append(ix.cpu()); coefs.append(cf.cpu())
    return torch.cat(shares), torch.cat(idxs), torch.cat(coefs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--fit", help="S fit seeded at --source L+1 (02_fit.py --lens S --source L+1 --targets mid,out)")
    ap.add_argument("--layer", type=int, help="with --identity-only: block L")
    ap.add_argument("--identity-only", action="store_true")
    ap.add_argument("--catalog", default=nlio.CATALOG)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--n-random", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--per-target", action="store_true")
    ap.add_argument("--queries", action="store_true")
    ap.add_argument("--heads", default="q,k", help="head atoms: q, k, q,k, or none")
    ap.add_argument("--head-rank", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    from neuron_lens import arch
    n_layers = arch.text_config(a.model).num_hidden_layers

    if a.identity_only:
        L, K_mid, K_out = a.layer, None, None
    else:
        L, K_mid, K_out = nlio.load_transport(a.fit, a.model)
    log(f"block L{L}; transport {'identity only' if K_mid is None else a.fit}")

    W = core.pole_writes(nlio.mlp(a.model, L)["down"]).to(dev)          # [2f, d] unit writes
    f, d = W.shape[0] // 2, W.shape[1]
    R = core.random_units(a.n_random, d, seed=1000 + L, device=dev)
    X = torch.cat([W, R])
    res, meta = {}, {"layer": L, "fit": a.fit, "k": a.k, "n_random": a.n_random, "pools": {}}
    full = {}  # every pool's whole pursuit, poles then random directions: L<layer>.supports.pt

    def run(name, A):
        log(f"{name}: {A.shape[0]:,} atoms")
        sh, ix, cf = pursue(A, X, a.k, a.batch)
        band, lo, hi = core.bands(sh[:2 * f], sh[2 * f:])
        res[name] = (sh[:2 * f], band, ix[:2 * f], cf[:2 * f])
        full[name] = {"share": sh.float(), "idx": ix.int(), "coef": cf.half()}
        meta["pools"][name] = {"atoms": int(A.shape[0]), "random_p01": lo, "random_p99": hi,
                               "random_median": float(sh[2 * f:].median())}

    U = nlio.unembed(a.model).to(dev)
    run("tok_id", core.unit_rows(U).to(torch.bfloat16))
    if K_out is not None:
        run("tok_fit", core.pull_back(U, K_out[n_layers - 1].to(dev)).to(torch.bfloat16))
    del U

    keys = {}
    sides = [] if a.heads == "none" else a.heads.split(",")
    for sfx, Km, Ko in (("id", None, None),) + ((("fit", K_mid, K_out),) if K_mid is not None else ()):
        pool = neuron_pool(a.model, L, n_layers, Km, a.catalog, dev)
        order = sorted(pool)
        nb_keys = [f"L{lp}:n{i % (pool[lp].shape[0] // 2)}{'+' if i < pool[lp].shape[0] // 2 else '-'}"
                   for lp in order for i in range(pool[lp].shape[0])]
        A_nb = torch.cat([pool[lp] for lp in order])
        keys[f"nb_{sfx}"] = nb_keys
        run(f"nb_{sfx}", A_nb)
        if a.per_target:  # one later layer at a time: the trajectory (identity too, as its control)
            start = 0
            for lp in order:
                n_lp = pool[lp].shape[0]
                keys[f"nb_{sfx}@{lp}"] = nb_keys[start:start + n_lp]
                start += n_lp
                run(f"nb_{sfx}@{lp}", pool[lp])
        del pool
        if sides:
            A_hd, hd_keys = head_pool(a.model, L, n_layers, Ko, dev, sides, a.head_rank)
            keys[f"hd_{sfx}"], keys[f"nbh_{sfx}"] = hd_keys, nb_keys + hd_keys
            run(f"hd_{sfx}", A_hd)
            run(f"nbh_{sfx}", torch.cat([A_nb, A_hd]))
            del A_hd
        del A_nb

    if a.queries:
        e = {"q_id": ([], []), "q_fit": ([], [])}
        q_layers = list(range(L + 1, n_layers))
        for m in range(L + 1, n_layers):
            Wq, g, H = (t.to(dev) if torch.is_tensor(t) else t for t in nlio.queries(a.model, m))
            e["q_id"][0].append(core.query_energy(W, Wq, g, H).cpu()); e["q_id"][1].append(core.query_energy(R, Wq, g, H).cpu())
            if K_out is not None:
                K = K_out[m - 1].to(dev) if m - 1 > L else None
                Wt, Rt = (W, R) if K is None else (W @ K.T, R @ K.T)
                e["q_fit"][0].append(core.query_energy(Wt, Wq, g, H).cpu()); e["q_fit"][1].append(core.query_energy(Rt, Wq, g, H).cpu())
        for name, (et, er) in e.items():
            if et:
                res[name] = core.strongly_aligned(et, er)
                # raw per-head query energies [later layer, row, head], fp16: thresholds can be redone later
                full[name] = {"layers": q_layers, "poles": torch.stack(et).half(), "random": torch.stack(er).half()}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = {"layer": pa.array([L] * 2 * f, pa.int16()), "neuron": pa.array(list(range(f)) * 2, pa.int32()),
            "pole": pa.array([1] * f + [-1] * f, pa.int8())}
    for name, v in res.items():
        if name.startswith("q_"):
            cols[f"{name}_heads"] = pa.array(v[0].numpy()); cols[f"{name}_strong"] = pa.array(v[1].numpy())
        else:
            cols[f"share_{name}"] = pa.array(v[0].numpy()); cols[f"band_{name}"] = pa.array(v[1].numpy())
    for name in [k for k in keys if k in res]:  # each pole's top 5 atoms: "L<l'>:n<neuron><sign>", "L<m>:q<head>" or "L<m>:k<key head>"
        sh, band, ix, cf = res[name]
        top = cf.argsort(1, descending=True)[:, :5]
        cols[f"top_{name}"] = pa.array([[keys[name][ix[r, j]] for j in top[r].tolist() if ix[r, j] >= 0]
                                        for r in range(2 * f)])
    pq.write_table(pa.table(cols), out / f"L{L:02d}.parquet")
    (out / f"L{L:02d}.json").write_text(json.dumps(meta, indent=1))
    # Everything the census computed, for analyses not planned yet: per pool, share / idx / coef of every row
    # (rows 0..2f-1 the poles, + then -; then the n_random random directions, seed 1000 + L), atom keys per pool
    # (tok_* pools: idx is the token id), and the raw query energies.
    keys["tok_id"] = keys["tok_fit"] = "token_id"
    torch.save({"meta": meta, "n_poles": 2 * f, "pools": {k: v for k, v in full.items() if not k.startswith("q_")},
                "keys": {k: v for k, v in keys.items() if k in full}, "queries": {k: v for k, v in full.items()
                                                                                  if k.startswith("q_")}},
               out / f"L{L:02d}.supports.pt")

    # summary: the bands of each pool, and how the neuron basis reads the poles the token basis can't
    for name, v in res.items():
        if not name.startswith("q_"):
            b = v[1]
            log(f"{name:12s} high {float((b == 1).float().mean()):.3f}  mid {float((b == 0).float().mean()):.3f}  "
                f"low {float((b == -1).float().mean()):.3f}  median share {float(v[0].median()):.3f}")
    base = "tok_fit" if "tok_fit" in res else "tok_id"
    for nb in [n for n in ("nb_fit", "nbh_fit", "hd_fit", "nb_id", "nbh_id", "hd_id") if n in res]:
        tb, nbb = res[base][1], res[nb][1]
        for lab, sel in (("low", tb == -1), ("middle", tb == 0), ("high", tb == 1)):
            if sel.any():
                log(f"{base} {lab:6s} ({int(sel.sum()):6d} poles): {nb} high {float((nbb[sel] == 1).float().mean()):.3f}")
    for q in ("q_id", "q_fit"):
        if q in res:
            low = res[base][1] == -1
            log(f"{q}: strongly aligned {float(res[q][1].float().mean()):.3f} of all poles, "
                f"{float(res[q][1][low].float().mean()) if low.any() else float('nan'):.3f} of {base}-low poles")


if __name__ == "__main__":
    main()
