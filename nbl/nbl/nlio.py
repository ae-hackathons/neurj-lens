"""Glue to Neuron Lens (github.com/stdlogits/neuron-lens, installed on the GPU box) and its released catalog.

Untested in the session that wrote it (no GPU, no Hugging Face access there): it calls only the Neuron Lens
functions named below, whose code was read: ``lenses.load_fits`` / ``lenses.means`` (S fits), ``neurons.directions``
(MLP rows times the MLP input norm, and the down projection), ``arch.final_scale``, ``metric.norm_weight`` and
``weights.tensors``. Catalog tables are a row per (neuron, pole), + poles of neurons 0..f-1 then - poles.
"""
from __future__ import annotations

from pathlib import Path

import torch

import os

CATALOG = os.environ.get("NBL_CATALOG", "hf://datasets/stdlogits/neuron-lens-qwen3/qwen3-8b")


def _offline_checkpoint_keys() -> None:
    """Neuron Lens lists a checkpoint's tensor names with ``huggingface_hub.get_safetensors_metadata``, a Hub API
    call that fails under ``HF_HUB_OFFLINE=1`` (the cluster jobs run offline). Offline, read the same names from the
    cached ``model.safetensors.index.json`` (or the one shard's header) with Neuron Lens's own ``weights`` helpers."""
    try:
        from huggingface_hub import constants
        from neuron_lens import anatomy, weights
    except ImportError:  # the tests' fake Neuron Lens has no anatomy
        return
    if not constants.HF_HUB_OFFLINE or getattr(anatomy.checkpoint_keys, "nbl_offline", False):
        return
    import functools

    @functools.cache
    def checkpoint_keys(model_id: str) -> frozenset[str]:
        shard_of = weights._weight_map(model_id, None)
        if shard_of is not None:
            return frozenset(shard_of)
        from safetensors import safe_open
        with safe_open(weights._shard_path(model_id, "model.safetensors", None), "pt") as f:
            return frozenset(f.keys())

    checkpoint_keys.nbl_offline = True
    anatomy.checkpoint_keys = checkpoint_keys  # arch, neurons and anatomy itself look it up on the module


_offline_checkpoint_keys()


def load_transport(fit: str | Path, model_id: str) -> tuple[int, torch.Tensor, torch.Tensor]:
    """``(L, K_mid, K_out)`` from an S-lens fit seeded at ``--source L+1`` (the output of block L, WorkspaceBench's
    layer L). ``K_mid[l']`` maps a vector at L to layer l''s MLP input, ``K_out[l']`` to layer l''s output
    (attention of layer l'+1 reads it; ``K_out[-1]`` is the final residual before the final norm)."""
    from neuron_lens.lenses import load_fits, means
    metas, acc = load_fits([Path(fit)], "S", model_id)
    meta = metas[0]
    source = int(meta.get("source", 0))
    if source < 1:
        raise ValueError(f"{fit}: an S fit seeded at the embeddings; fit with --source L+1")
    return source - 1, means(acc, meta, "mid").float(), means(acc, meta, "out").float()


def mlp(model_id: str, layer: int) -> dict:
    """``gate``, ``up`` [f, d] (times the MLP input norm's weight) and ``down`` [d, f], fp32."""
    from neuron_lens.neurons import directions
    w = directions(model_id, layer)
    return {"gate": w["gate"], "up": w["up"], "down": w["write"]}


def unembed(model_id: str) -> torch.Tensor:
    """``[V, d]``: the unembedding rows times the final norm's scale."""
    from neuron_lens import arch
    from neuron_lens.weights import tensors
    try:  # Qwen3-8B has its own lm_head; Qwen3-0.6B ties it to the embeddings
        w = tensors(model_id, ["lm_head.weight"])["lm_head.weight"]
    except (KeyError, RuntimeError, OSError):
        w = tensors(model_id, ["model.embed_tokens.weight"])["model.embed_tokens.weight"]
    return w.float() * arch.final_scale(model_id)


def queries(model_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(W_q [H·dh, d], g_in [d], H)`` of layer ``layer``'s attention (Qwen3 names)."""
    a = attention(model_id, layer)
    return a["q"], a["g"], a["H"]


def attention(model_id: str, layer: int) -> dict:
    """Layer ``layer``'s query and key projections, fp32: ``q`` [H·dh, d], ``k`` [KV·dh, d], the input norm's weight
    ``g`` [d] (both read the residual through it), ``H`` and ``KV`` (query heads ``h`` share key head ``h // (H/KV)``).
    The attention of block ``layer`` reads the output of block ``layer − 1``. Qwen3 names."""
    from neuron_lens import arch, metric
    from neuron_lens.weights import tensors
    names = {x: f"model.layers.{layer}.self_attn.{x}_proj.weight" for x in ("q", "k")}
    w = tensors(model_id, list(names.values()))
    tc = arch.text_config(model_id)
    return {"q": w[names["q"]].float(), "k": w[names["k"]].float(),
            "g": metric.norm_weight(model_id, "in", layer).float(),
            "H": tc.num_attention_heads, "KV": getattr(tc, "num_key_value_heads", tc.num_attention_heads)}


def head_labels(root: str = CATALOG) -> dict[tuple[int, int], dict]:
    """``{(layer, head): {fires, attends, writes}}`` from the catalog's ``heads/labels.parquet``."""
    import pandas as pd
    t = pd.read_parquet(f"{root}/heads/labels.parquet", columns=["layer", "head", "fires", "attends", "writes"])
    return {(int(r.layer), int(r.head)): {"fires": r.fires or "", "attends": r.attends or "", "writes": r.writes or ""}
            for r in t.itertuples(index=False)}


def _table(root: str, kind: str, layer: int, columns: list[str]):
    import pandas as pd
    return pd.read_parquet(f"{root}/neurons/{kind}/L{layer:02d}.parquet", columns=columns)


def lobe(layer: int, root: str = CATALOG) -> torch.Tensor:
    """``[2f]``: −1 for poles riding SiLU's negative lobe (``acts.neg_lobe`` > 0.5), else +1 (``catalog.lobe_signs``)."""
    t = _table(root, "acts", layer, ["neg_lobe"])
    return 1 - 2 * (torch.tensor(t["neg_lobe"].to_numpy()) > 0.5).float()


def labels(layer: int, f: int, root: str = CATALOG) -> list[dict]:
    """``[2f]`` dicts ``{fires, writes, fires_conf, writes_conf}`` in pole order (+ poles, then −)."""
    t = _table(root, "labels", layer, ["neuron", "pole", "fires", "fires_conf", "writes", "writes_conf"])
    out = [{"fires": "", "writes": "", "fires_conf": float("nan"), "writes_conf": float("nan")} for _ in range(2 * f)]
    for r in t.itertuples(index=False):
        i = int(r.neuron) + (0 if int(r.pole) > 0 else f)
        out[i] = {"fires": r.fires or "", "writes": r.writes or "",
                  "fires_conf": float(r.fires_conf), "writes_conf": float(r.writes_conf)}
    return out
