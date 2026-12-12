"""End to end on the fake Neuron Lens in tests/fake: the census script and every WorkspaceBench arm."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "fake"
sys.path[:0] = [str(FAKE), str(ROOT)]
from neuron_lens import N, D, F, V  # noqa: E402


def catalog(tmp: Path) -> Path:
    for L in range(N):
        for kind in ("acts", "labels"):
            (tmp / "neurons" / kind).mkdir(parents=True, exist_ok=True)
        neuron = list(range(F)) * 2
        pole = [1] * F + [-1] * F
        pq.write_table(pa.table({"layer": [L] * 2 * F, "neuron": neuron, "pole": pole,
                                 "neg_lobe": [0.9 if i % 5 == 0 else 0.1 for i in range(2 * F)]}),
                       tmp / "neurons" / "acts" / f"L{L:02d}.parquet")
        pq.write_table(pa.table({"layer": [L] * 2 * F, "neuron": neuron, "pole": pole,
                                 "fires": [f"f{L}.{n}{'+' if p > 0 else '-'}" if n != 3 else "" for n, p in zip(neuron, pole)],
                                 "fires_conf": [0.5] * 2 * F,
                                 "writes": [f"w{L}.{n}{'+' if p > 0 else '-'}" for n, p in zip(neuron, pole)],
                                 "writes_conf": [0.5] * 2 * F}), tmp / "neurons" / "labels" / f"L{L:02d}.parquet")
    (tmp / "heads").mkdir(exist_ok=True)
    rows = [(L, h) for L in range(N) for h in range(4)]
    pq.write_table(pa.table({"layer": [r[0] for r in rows], "head": [r[1] for r in rows],
                             "fires": [f"hf{L}.{h}" for L, h in rows], "attends": [f"ha{L}.{h}" for L, h in rows],
                             "writes": [f"hw{L}.{h}" for L, h in rows]}), tmp / "heads" / "labels.parquet")
    return tmp


def fit(tmp: Path, source: int, identity: bool) -> Path:
    g = torch.Generator().manual_seed(source)
    K = lambda: torch.eye(D) if identity else torch.eye(D) + 0.3 * torch.randn(D, D, generator=g)
    p = tmp / f"s-fake-L{N}-from{source}-{'id' if identity else 'rand'}-dclm.pt"
    torch.save({"meta": {"source": source}, "mid": torch.stack([K() for _ in range(N)]),
                "out": torch.stack([K() for _ in range(N)])}, p)
    return p


def census(tmp, fitp, out):
    env = {**os.environ, "PYTHONPATH": f"{FAKE}:{ROOT}"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "census.py"), "--model", "fake", "--fit", str(fitp),
                        "--catalog", str(tmp), "--out", str(out), "--device", "cpu", "--n-random", "256",
                        "--k", "5", "--per-target", "--queries", "--head-rank", "2"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return pd.read_parquet(out / "L02.parquet"), r.stdout


def test_census_identity_fit_equals_identity_pool(tmp_path):
    cat = catalog(tmp_path / "cat")
    t, log = census(cat, fit(tmp_path, 3, identity=True), tmp_path / "id")
    assert len(t) == 2 * F
    assert (t.share_nb_fit - t.share_nb_id).abs().max() < 1e-4
    assert (t.share_tok_fit - t.share_tok_id).abs().max() < 1e-4
    assert (t.q_fit_heads == t.q_id_heads).all()
    assert {"share_nb_fit@3", "share_nb_fit@5", "band_nb_fit", "top_nb_fit", "share_hd_fit", "share_nbh_fit",
            "share_hd_id", "share_nbh_id", "top_nbh_fit"} <= set(t.columns)
    assert (t.share_hd_fit - t.share_hd_id).abs().max() < 1e-4
    # (no check that the bigger pool explains more: greedy pursuit is not monotone in its atoms; the random bands absorb it)
    assert all(x.startswith("L") and x.split(":")[1][0] in "nqk" for row in t.top_nbh_fit for x in row)
    assert any(x.split(":")[1][0] in "qk" for row in t.top_nbh_fit for x in row)
    assert "nb_fit" in log


def test_census_random_transport_differs(tmp_path):
    cat = catalog(tmp_path / "cat")
    t, _ = census(cat, fit(tmp_path, 3, identity=False), tmp_path / "rand")
    assert (t.share_nb_fit - t.share_nb_id).abs().max() > 1e-3
    assert t.share_nb_fit.between(-1e-4, 1 + 1e-4).all()


class FakeNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(D) * 1.5)


def backend():
    from neuron_lens import rnd
    tok = SimpleNamespace(convert_ids_to_tokens=lambda ids: [f"Ġt{i}" for i in ids])
    return SimpleNamespace(device="cpu", tokenizer=tok, unembed=rnd(V, D, seed=1), final_norm=FakeNorm(), n_layers=N)


def test_bench_arms(tmp_path, monkeypatch):
    cat = catalog(tmp_path / "cat")
    f = fit(tmp_path, 3, identity=True)
    monkeypatch.setenv("NBL_FITS", str(f))
    monkeypatch.setenv("NBL_CATALOG", str(cat))
    monkeypatch.setenv("NBL_LAYERS", "2")
    from nbl import wsb
    h = torch.randn(D)
    arms = {}
    for cls in (wsb.SameFitTokens, wsb.IdentityTokens, wsb.NeuronsFit, wsb.NeuronsOnlyFit, wsb.NeuronsShuffled,
                wsb.NeuronsIdentity):
        m = cls(model_id="fake")
        assert m.layers == [2], (cls, m.layers)
        m.bind(backend())
        arms[cls.__name__] = m.read(h, 2)
    nf, ni, ns, no = arms["NeuronsFit"], arms["NeuronsIdentity"], arms["NeuronsShuffled"], arms["NeuronsOnlyFit"]
    is_neuron = lambda t: t.startswith("fires on f") or (t.startswith("w") and ".3" in t)
    is_head = lambda t: t.startswith("attention looking for ha") or t.startswith("marks this token for attention to ha")
    assert len(nf.tokens) == 10 and all(is_neuron(t) or is_head(t) for t in nf.tokens)
    assert all(is_neuron(t) for t in no.tokens)                        # the neurons-only arm has no head lines
    assert nf.tokens == ni.tokens and nf.scores == ni.scores          # identity fit = identity transport
    assert ns.tokens != nf.tokens                                      # same atoms, labels permuted between units
    assert all(not t.startswith("fires on f3.3") for t in nf.tokens)   # an empty fires label falls back to writes
    assert arms["SameFitTokens"].tokens == arms["IdentityTokens"].tokens
    num = lambda t: int(t.split(".")[0].split("f")[-1].split("w")[-1].split("a")[-1])
    assert all(num(t) > 2 for t in nf.tokens)                          # only later layers' units
    m = wsb.NeuronsFit(model_id="fake", k=200, heads="q,k", head_cap=1.0)  # key side is off in the bench by default
    m.bind(backend())
    allt = m.read(h, 2).tokens
    assert any(t.startswith("attention looking for ha") for t in allt)
    assert any(t.startswith("marks this token for attention to ha") and " / " in t for t in allt)  # a key head joins its query heads


def test_identity_arms_follow_the_fits(tmp_path, monkeypatch):
    f = fit(tmp_path, 3, identity=True)
    monkeypatch.setenv("NBL_FITS", str(f))
    monkeypatch.delenv("NBL_LAYERS", raising=False)
    from nbl import wsb
    assert wsb.NeuronsIdentity(model_id="fake").layers == [2]
    assert wsb.IdentityTokens(model_id="fake").layers == [2]
    monkeypatch.setenv("NBL_LAYERS", "1")
    assert wsb.NeuronsIdentity(model_id="fake").layers == [1]


def test_head_lines_capped(tmp_path, monkeypatch):
    cat = catalog(tmp_path / "cat")
    f = fit(tmp_path, 3, identity=True)
    monkeypatch.setenv("NBL_FITS", str(f))
    monkeypatch.setenv("NBL_CATALOG", str(cat))
    from nbl import wsb
    h = torch.randn(D)
    is_head = lambda t: t.startswith("attention ") or t.startswith("marks this token")
    for cap, sides in ((0.3, "q,k"), (0.0, "q,k"), (1.0, "q")):
        m = wsb.NeuronsFit(model_id="fake", k=10, heads=sides, head_cap=cap)
        m.bind(backend())
        lines = m.read(h, 2).tokens
        assert sum(map(is_head, lines)) <= int(cap * 10), (cap, lines)
        if sides == "q":
            assert not any(t.startswith("marks this token") for t in lines)
    m = wsb.NeuronsFit(model_id="fake", k=10)
    assert m.heads is None  # default from NBL_HEADS, q


def test_census_saves_supports(tmp_path):
    cat = catalog(tmp_path / "cat")
    census(cat, fit(tmp_path, 3, identity=False), tmp_path / "rand")
    sup = torch.load(tmp_path / "rand" / "L02.supports.pt", weights_only=False)
    n = sup["n_poles"] + sup["meta"]["n_random"]
    for name in ("tok_id", "tok_fit", "nb_id", "nb_fit", "nb_id@3", "nb_fit@3", "hd_fit", "nbh_fit"):
        p = sup["pools"][name]
        assert p["share"].shape == (n,) and p["idx"].shape == (n, 5) and p["coef"].shape == (n, 5), name
    assert sup["keys"]["tok_fit"] == "token_id" and len(sup["keys"]["nb_fit@3"]) == 2 * F
    q = sup["queries"]["q_fit"]
    assert q["poles"].shape[:2] == (len(q["layers"]), sup["n_poles"]) and q["random"].shape[1] == sup["meta"]["n_random"]


def test_bench_dump(tmp_path, monkeypatch):
    cat = catalog(tmp_path / "cat")
    monkeypatch.setenv("NBL_FITS", str(fit(tmp_path, 3, identity=False)))
    monkeypatch.setenv("NBL_CATALOG", str(cat))
    monkeypatch.setenv("NBL_DUMP_TOPK", "16")
    from nbl import wsb
    for cls in (wsb.NeuronsFit, wsb.SameFitTokens):
        monkeypatch.setenv("NBL_DUMP", str(tmp_path / "dump" / cls.__name__))
        m = cls(model_id="fake")
        m.bind(backend())
        hs = [torch.randn(D) for _ in range(3)]
        outs = [m.read(h, 2) for h in hs]
        m._flush()
        r = torch.load(str(tmp_path / "dump" / cls.__name__) + ".reads.pt", weights_only=False)
        a = torch.load(str(tmp_path / "dump" / cls.__name__) + ".atoms.pt", weights_only=False)
        assert r["ids"].shape == (3, 16) and r["layer"].tolist() == [2, 2, 2]
        if cls is wsb.NeuronsFit:
            ident = a["atoms"]["per_layer"][2]
            assert len(ident["kind"]) == m._atoms[2].shape[0] == len(ident["unit"])
            top = r["ids"][0, 0].item()   # the dump's best atom is the readout's first line
            assert m._text[2][top] == outs[0].tokens[0]
            assert (ident["layer"] > 2).all()
        else:
            assert a["atoms"][2] == "token_id"
