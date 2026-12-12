"""The firing gate: a neuron pole counts at a read only if it fired unusually there, by its own catalog level.

A pole's activation is its neuron's SwiGLU output (what enters ``down_proj``) with the pole's sign, + poles first
then - poles, the catalog's row order. "Unusual" is that activation over the pole's catalog ``q999`` (the top 0.1%
of its tokens in the labelling corpus): a ratio of 1 or more is a firing.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch


def pole_acts(act: torch.Tensor) -> torch.Tensor:
    """``[n, f]`` neuron activations -> ``[n, 2f]`` pole activations: + poles (``act``), then - poles (``-act``)."""
    return torch.cat([act, -act], dim=-1)


def unusual(acts: dict[int, torch.Tensor], q999: dict[int, torch.Tensor], layers: Sequence[int]) -> torch.Tensor:
    """``[n, len(layers) * 2f]``: per position, every pole of ``layers`` (in that order) as activation / q999."""
    return torch.cat([pole_acts(acts[lp]) / q999[lp].clamp_min(1e-6) for lp in layers], dim=-1)


def flat_index(atom_layer: torch.Tensor, atom_row: torch.Tensor, layers: Sequence[int], two_f: int) -> torch.Tensor:
    """Each atom's column in :func:`unusual`'s table (atoms are poles: ``row`` indexes 2f, + then -)."""
    lut = torch.full((max(layers) + 1,), -1, dtype=torch.long)
    lut[torch.tensor(list(layers))] = torch.arange(len(layers))
    at = lut[atom_layer.long()]
    if (at < 0).any():
        raise ValueError("an atom's layer is not in the table")
    return at * two_f + atom_row.long()


def lines(order: Iterable[int], texts: Sequence[str], k: int, keep: Sequence[bool] | None = None
          ) -> tuple[list[str], list[int]]:
    """The first ``k`` distinct non-empty texts along ``order`` (atom indices, best first), skipping atoms whose
    ``keep`` is false: the readout's dedup (two poles with one label show once)."""
    out_t: list[str] = []
    out_i: list[int] = []
    seen: set[str] = set()
    for i in order:
        if keep is not None and not keep[i]:
            continue
        t = texts[i]
        if not t or t in seen:
            continue
        seen.add(t)
        out_t.append(t)
        out_i.append(i)
        if len(out_t) == k:
            break
    return out_t, out_i


def picks(s: torch.Tensor, r999: torch.Tensor, r99: torch.Tensor, texts: Sequence[str], pool: int, k: int
          ) -> dict[str, tuple[list[str], list[int]]]:
    """One read's four readouts from its forecast scores ``s`` and each atom's activation / q999 and / q99:
    the ungated forecast, the forecast's top ``pool`` gated at q999 and at q99, and the fired atoms by activation."""
    _, i = torch.topk(s, min(pool, len(s)))
    fo = torch.nonzero(r999 >= 1).squeeze(1)
    fo = fo[torch.argsort(r999[fo], descending=True, stable=True)]
    return {"NeuronsOnlyFit": lines(i.tolist(), texts, k),
            "GatedFit": lines(i[r999[i] >= 1].tolist(), texts, k),
            "GatedFitQ99": lines(i[r99[i] >= 1].tolist(), texts, k),
            "FiredOnly": lines(fo.tolist(), texts, k)}
