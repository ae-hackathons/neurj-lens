"""WorkspaceBench readout methods for the neuron-basis lens and its controls (the bench's method contract:
``name``, ``layers``, ``sampling_kind``, ``bind(backend)``, ``read(h, layer) -> Readout``).

Every arm scores the same way, ``atom · (h − μ_L)`` with unit atoms at the read layer, so arms differ only in
the atoms: the J-lens arm of record's magnitude-free cosine readout, ``(W_U J h) / ‖Jᵀ W_U[t]‖``.

Arms (shell: ``method=nbl.wsb:<Class>``; configure with environment variables, below):
  SameFitTokens      tokens through the same S fit to the final residual: the baseline (J-lens under RelP)
  NeuronsFit         labelled later neuron poles and attention heads pulled back through the same S fit: the
                     proposed lens. Head lines: "attention looking for X; copies Y" (query side) and "marks this
                     token for attention to X" (key side), from Neuron Lens's head labels
  NeuronsOnlyFit     NeuronsFit without heads: what the heads add
  NeuronsShuffled    NeuronsFit with labels permuted within each later layer: what plausible labels score by luck
  NeuronsIdentity    later poles' read rows with no transport: the free control
  IdentityTokens     unembedding rows with no transport (logit-lens cosine)

Environment:
  NBL_FITS     comma-separated S fits, one per read layer (``s-qwen3-8b-L36-from<L+1>-dclm.pt``); the read layers
               are taken from the ``-from<N>`` in each name (L = N − 1)
  NBL_LAYERS   read layers for the identity arms (default: NBL_FITS's layers if set, else the Qwen3-8B grid)
  NBL_MODEL    the model's Hugging Face id (default Qwen/Qwen3-8B; Qwen/Qwen3-0.6B for the CPU smoke run)
  NBL_CATALOG  Neuron Lens catalog root (default the Hugging Face dataset, qwen3-8b)
  NBL_STATS    optional ``scripts/residual_stats.py`` output: per-layer residual means to centre h
  NBL_LABEL    both | fires | writes (default both)
  NBL_HEADS    head atoms in the neuron arms: q (default) | q,k | k | none. Key-side atoms (attention-sink keys
               match almost any vector) crowded the 0.6B smoke readouts, so the bench leaves them out; the census keeps them
  NBL_HEAD_CAP most of the k readout lines that may be head lines (default 0.3)
  NBL_DUMP     optional path prefix: also save, for later analysis, ``<prefix>.atoms.pt`` (what every atom index
               is, per read layer) and ``<prefix>.reads.pt`` (each read's top NBL_DUMP_TOPK atoms and scores before
               any dedup, head cap or label filter, in read order = the readout file's line order). The residuals
               themselves are in WorkspaceBench's store (``store=``), so any other readout can be recomputed from them.
"""
from __future__ import annotations

import atexit
import os
import re
from dataclasses import dataclass, field
from typing import Any

import torch

from nbl import core, nlio

try:  # inside WorkspaceBench
    from wsbench.produce.methods import Readout
    from wsbench.produce.render import display_tokens
except ImportError:  # tests
    @dataclass
    class Readout:  # type: ignore[no-redef]
        tokens: list | None = None
        scores: list | None = None
        samples: list | None = None

    def display_tokens(tok, ids):  # type: ignore[no-redef]
        return [str(i) for i in ids]


def _fits() -> dict[int, str]:
    paths = [p for p in os.environ.get("NBL_FITS", "").split(",") if p]
    out = {}
    for p in paths:
        m = re.search(r"-from(\d+)-", os.path.basename(p))
        if not m:
            raise ValueError(f"{p}: no -from<N>- in the name; an S fit seeded with --source N")
        out[int(m[1]) - 1] = p
    return out


def _layers(transport: str) -> list[int]:
    if transport == "fit":
        return sorted(_fits())
    if os.environ.get("NBL_LAYERS"):
        return [int(x) for x in os.environ["NBL_LAYERS"].split(",")]
    if _fits():  # the identity arms read where the fitted arms read
        return sorted(_fits())
    return [11, 14, 16, 18, 20, 22, 25, 27, 29, 32, 34]  # WorkspaceBench's Qwen3-8B grid


def _dump_prefix() -> str:
    return os.environ.get("NBL_DUMP", "")


def label_text(lab: dict, mode: str) -> str:
    fires, writes = lab.get("fires", "").strip(), lab.get("writes", "").strip()
    if mode == "fires":
        return fires
    if mode == "writes":
        return writes
    if fires and writes:
        return f"fires on {fires}; writes {writes}"
    return fires or writes


@dataclass
class _Base:
    name: str = "nbl"
    transport: str = "fit"           # fit | identity
    layers: list[int] | None = None
    sampling_kind: str = "tokens10"
    k: int = 10
    model_id: str = field(default_factory=lambda: os.environ.get("NBL_MODEL", "Qwen/Qwen3-8B"))
    _atoms: dict = field(default_factory=dict, repr=False)
    _mu: dict = field(default_factory=dict, repr=False)
    _dev: Any = field(default=None, repr=False)
    _dump: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        if self.layers is None:
            self.layers = _layers(self.transport)

    def _transports(self, L: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.transport == "identity":
            return None, None
        src, K_mid, K_out = nlio.load_transport(_fits()[L], self.model_id)
        assert src == L, (src, L)
        return K_mid, K_out

    def _load_stats(self):
        p = os.environ.get("NBL_STATS")
        if p:
            mu = torch.load(p, map_location="cpu")["mean"]
            self._mu = {int(L): v.float().to(self._dev) for L, v in mu.items()}

    def _scores(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        s = core.readout_scores(self._atoms[layer], h.to(self._dev).float(), self._mu.get(layer))
        if _dump_prefix():  # each read's top atoms before any filtering, in read order
            v, i = torch.topk(s, min(len(s), int(os.environ.get("NBL_DUMP_TOPK", "256"))))
            self._dump.append((layer, i.int().cpu(), v.float().cpu()))  # fp32: fp16 overflows past 65504
            if len(self._dump) % 5000 == 0:
                self._flush()
        return s

    def _flush(self) -> None:
        if not (_dump_prefix() and self._dump):
            return
        tmp = _dump_prefix() + ".reads.pt.tmp"
        pad = torch.nn.utils.rnn.pad_sequence
        torch.save({"arm": self.name, "layer": torch.tensor([d[0] for d in self._dump], dtype=torch.int16),
                    "ids": pad([d[1] for d in self._dump], batch_first=True, padding_value=-1),
                    "scores": pad([d[2] for d in self._dump], batch_first=True, padding_value=0)}, tmp)
        os.replace(tmp, _dump_prefix() + ".reads.pt")

    def _save_atoms(self, atoms: dict) -> None:
        """``<prefix>.atoms.pt``: per read layer, what each atom index is; and flush the reads at exit."""
        if not _dump_prefix():
            return
        os.makedirs(os.path.dirname(_dump_prefix()) or ".", exist_ok=True)
        torch.save({"arm": self.name, "transport": self.transport, "layers": self.layers, "atoms": atoms,
                    "env": {k: v for k, v in os.environ.items() if k.startswith("NBL_")}}, _dump_prefix() + ".atoms.pt")
        atexit.register(self._flush)


@dataclass
class _Tokens(_Base):
    _tok: Any = field(default=None, repr=False)

    def bind(self, backend) -> None:
        self._dev, self._tok = backend.device, backend.tokenizer
        U = backend.unembed.float() * backend.final_norm.weight.float()  # Qwen3's RMSNorm multiplies by its weight
        for L in self.layers:
            _, K_out = self._transports(L)
            K = None if K_out is None else K_out[-1].to(self._dev)
            self._atoms[L] = core.pull_back(U.to(self._dev), K).to(torch.bfloat16)
        self._load_stats()
        self._save_atoms({L: "token_id" for L in self.layers})

    def read(self, h, layer: int):
        vals, ids = torch.topk(self._scores(h, layer), self.k)
        return Readout(tokens=display_tokens(self._tok, ids.tolist()), scores=[round(v, 4) for v in vals.tolist()])


def head_text(lab: dict, side: str, mode: str) -> str:
    """A head line. ``side`` q: what the vector would make the head look for; k: that it marks this token for it."""
    look = (lab.get("attends") or lab.get("fires") or "").strip()
    copy = re.sub(r"^cop(?:y|ies)\s+", "", (lab.get("writes") or "").strip(), flags=re.I)  # labels often start "copies"
    if side == "q":
        if mode == "writes":
            return f"attention that copies {copy}" if copy else ""
        if mode == "fires":
            return f"attention looking for {look}" if look else ""
        return f"attention looking for {look}; copies {copy}" if look and copy else (
            f"attention looking for {look}" if look else (f"attention that copies {copy}" if copy else ""))
    if mode == "writes":
        return f"marks this token for attention that copies {copy}" if copy else ""
    return f"marks this token for attention to {look}" if look else ""


def _join(labs: list[dict]) -> dict:
    """One key head's label from the query heads that share it: their labels, deduplicated, joined."""
    out = {}
    for k in ("attends", "fires", "writes"):
        seen = []
        for lab in labs:
            t = (lab.get(k) or "").strip()
            if t and t not in seen:
                seen.append(t)
        out[k] = " / ".join(seen[:3])
    return out


@dataclass
class _Neurons(_Base):
    label: str = ""
    shuffle_seed: int = -1
    catalog: str = ""
    heads: str | None = None        # "q" (default, or NBL_HEADS), "q,k", "k", or "none"
    head_rank: int = 4
    head_cap: float | None = None   # most of the k lines that may be head lines (default 0.3, or NBL_HEAD_CAP)
    _text: dict = field(default_factory=dict, repr=False)
    _kind: dict = field(default_factory=dict, repr=False)
    _conf: dict = field(default_factory=dict, repr=False)
    _ident: dict = field(default_factory=dict, repr=False)   # per read layer: kind, layer, row, unit of each atom

    def _units(self, root: str, mode: str, n: int) -> None:
        """Later units of every layer, once: ``(kind, layer) -> (rows [m, d] at their own read point, unit of each
        row, text of each unit)``. Kinds: neurons (rows at layer l''s MLP input), q and k (rows at block m−1's output)."""
        self._cache, sides = {}, [x for x in (self.heads or os.environ.get("NBL_HEADS", "q")).split(",") if x != "none"]
        hl = nlio.head_labels(root) if sides else {}
        for lp in range(min(self.layers) + 1, n):
            w = nlio.mlp(self.model_id, lp)
            f = w["gate"].shape[0]
            labs = nlio.labels(lp, f, root)
            texts = [label_text(x, mode) for x in labs]
            rows = core.pole_read_rows(w["gate"], w["up"], nlio.lobe(lp, root))
            self._conf[lp] = torch.tensor([[x["fires_conf"], x["writes_conf"]] for x in labs], dtype=torch.float16)
            self._cache[("n", lp)] = (rows.to(torch.bfloat16), list(range(2 * f)), texts)
            if sides:
                at = nlio.attention(self.model_id, lp)
                H, KV, r = at["H"], at["KV"], self.head_rank
                for side in sides:
                    W, nu = (at["q"], H) if side == "q" else (at["k"], KV)
                    rows = core.signed(core.head_read_rows(W, at["g"], nu, r))
                    if side == "q":
                        labs = [hl.get((lp, h), {}) for h in range(H)]
                    else:
                        labs = [_join([hl.get((lp, h), {}) for h in range(H) if h // (H // KV) == kv]) for kv in range(KV)]
                    unit = [core.signed_unit(i, nu, r) for i in range(rows.shape[0])]
                    self._cache[(side, lp)] = (rows.to(torch.bfloat16), unit, [head_text(x, side, mode) for x in labs])

    def bind(self, backend) -> None:
        self._dev = backend.device
        mode = self.label or os.environ.get("NBL_LABEL", "both")
        root = self.catalog or os.environ.get("NBL_CATALOG", nlio.CATALOG)
        n = backend.n_layers if hasattr(backend, "n_layers") else len(backend.blocks)
        self._units(root, mode, n)
        ident = {}  # per read layer, what each atom index is: kind (0 neuron pole, 1 query, 2 key), layer, row, unit
        for L in self.layers:
            K_mid, K_out = self._transports(L)
            atoms, text, kinds, idk, idl, idr, idu = [], [], [], [], [], [], []
            for (kind, lp), (rows, unit, texts) in sorted(self._cache.items(), key=lambda kv: (kv[0][1], kv[0][0])):
                if lp <= L:
                    continue
                if self.shuffle_seed >= 0:  # permute labels between units of one kind and layer
                    g = torch.Generator().manual_seed(self.shuffle_seed + 1000 * L + lp + {"n": 0, "q": 300, "k": 600}[kind])
                    texts = [texts[i] for i in torch.randperm(len(texts), generator=g).tolist()]
                keep = [i for i, u in enumerate(unit) if texts[u]]
                if not keep:
                    continue
                if kind == "n":
                    K = None if K_mid is None else K_mid[lp].to(self._dev)
                else:  # block lp's attention reads block lp−1's output
                    K = None if (K_out is None or lp - 1 == L) else K_out[lp - 1].to(self._dev)
                atoms.append(core.pull_back(rows[keep].to(self._dev).float(), K).to(torch.bfloat16))
                text += [texts[unit[i]] for i in keep]
                kinds += [kind] * len(keep)
                idk += [{"n": 0, "q": 1, "k": 2}[kind]] * len(keep)
                idl += [lp] * len(keep)
                idr += keep                      # the row within that kind and layer (a pole, or a head direction)
                idu += [unit[i] for i in keep]   # the unit it belongs to (the pole, or the head)
            self._atoms[L], self._text[L], self._kind[L] = torch.cat(atoms), text, kinds
            ident[L] = {"kind": torch.tensor(idk, dtype=torch.int8), "layer": torch.tensor(idl, dtype=torch.int16),
                        "row": torch.tensor(idr, dtype=torch.int32), "unit": torch.tensor(idu, dtype=torch.int32)}
        self._ident = ident
        self._load_stats()
        self._save_atoms({"per_layer": ident, "conf": self._conf, "label": mode, "shuffle_seed": self.shuffle_seed,
                          "head_rank": self.head_rank})

    def read(self, h, layer: int):
        s = self._scores(h, layer)
        vals, ids = torch.topk(s, min(len(s), 64 * self.k))
        cap = self.head_cap if self.head_cap is not None else float(os.environ.get("NBL_HEAD_CAP", "0.3"))
        max_heads, n_heads = int(cap * self.k), 0
        tokens, scores, seen = [], [], set()
        for v, i in zip(vals.tolist(), ids.tolist()):
            t = self._text[layer][i]
            if t in seen:  # a head's several directions, or two poles with one label, show once
                continue
            if self._kind[layer][i] != "n":  # head lines take at most a share of the readout
                if n_heads >= max_heads:
                    continue
                n_heads += 1
            seen.add(t)
            tokens.append(t)
            scores.append(round(v, 4))
            if len(tokens) == self.k:
                break
        return Readout(tokens=tokens, scores=scores)


@dataclass
class SameFitTokens(_Tokens):
    name: str = "nbl_tokens_fit"
    transport: str = "fit"


@dataclass
class IdentityTokens(_Tokens):
    name: str = "nbl_tokens_identity"
    transport: str = "identity"


@dataclass
class NeuronsFit(_Neurons):
    name: str = "nbl_neurons_fit"
    transport: str = "fit"


@dataclass
class NeuronsOnlyFit(_Neurons):
    name: str = "nbl_neurons_only_fit"
    transport: str = "fit"
    heads: str | None = "none"


@dataclass
class NeuronsShuffled(_Neurons):
    name: str = "nbl_neurons_shuffled"
    transport: str = "fit"
    shuffle_seed: int = 7


@dataclass
class NeuronsIdentity(_Neurons):
    name: str = "nbl_neurons_identity"
    transport: str = "identity"
