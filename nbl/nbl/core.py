"""Pure-torch pieces, with no model or file I/O, so they can be tested on synthetic data.

Conventions
-----------
- A transport ``K`` from the S-lens fit maps a vector at the source (the output of block L, a
  WorkspaceBench layer L) to a vector at a target: ``h_t = K @ h_s``. Rows of a batch transport as
  ``X @ K.T``; a covector ``p`` at the target pulls back to the source as ``p @ K``.
- An atom is a unit row at the source. Token atoms are rows of ``W_U diag(g_final) K_final``;
  neuron atoms are pole read rows at a later MLP input pulled back, ``P K_mid``. Both are compared
  with an output vector by Euclidean cosine, as the Anthropic neuron-basis post does for J-share.
"""
from __future__ import annotations

import torch

TINY = 1e-12


def unit_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(TINY)


def pull_back(rows: torch.Tensor, K: torch.Tensor | None) -> torch.Tensor:
    """Unit atoms at the source from covector rows ``[n, d]`` at a target; ``K`` None is identity transport."""
    return unit_rows(rows if K is None else rows @ K)


def pole_read_rows(gate: torch.Tensor, up: torch.Tensor, lobe: torch.Tensor) -> torch.Tensor:
    """``[2f, d]`` read rows, + poles then - poles, as Neuron Lens's ``neurons.read_rows`` with Euclidean unit rows:
    ``a + b`` and ``a - b``, or ``-b`` and ``b`` for poles on SiLU's negative lobe (``lobe`` [2f], -1 there).
    ``gate`` and ``up`` are ``[f, d]`` rows already multiplied by the MLP input norm's weight."""
    a, b = unit_rows(gate), unit_rows(up)
    return torch.where(lobe.to(a)[:, None] < 0, torch.cat([-b, b]), torch.cat([a + b, a - b]))


def pole_writes(down: torch.Tensor) -> torch.Tensor:
    """``[2f, d]`` unit writes from ``down_proj.weight`` ``[d, f]``: ``+w`` for + poles, then ``-w`` for - poles."""
    w = unit_rows(down.T)
    return torch.cat([w, -w])


# ------------------------------------------------------------------------- attention-head atoms

def head_read_rows(W: torch.Tensor, g: torch.Tensor, n_heads: int, r: int) -> torch.Tensor:
    """``[n_heads, r, d]``: for each head, the top ``r`` right singular vectors of ``W_h diag(g)``, the residual
    directions its query (``W`` = q_proj) or key (``W`` = k_proj, one per key head) responds to most.

    A head reads a whole subspace, not one direction. Its few strongest directions, taken with both signs (see
    ``signed``), stand in for it, so that it costs the pursuit a handful of atoms, as a neuron pole costs one, and does
    not let 25 picks of 128-dimensional subspaces explain most of any vector."""
    M = (W * g).view(n_heads, -1, W.shape[1])
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return Vh[:, :r]


def signed(rows: torch.Tensor) -> torch.Tensor:
    """``[n, r, d]`` -> ``[2·n·r, d]``: every direction, then every direction negated. Atom ``i`` belongs to unit
    ``(i mod n·r) // r``."""
    x = rows.reshape(-1, rows.shape[-1])
    return torch.cat([x, -x])


def signed_unit(i: int, n: int, r: int) -> int:
    return (i % (n * r)) // r


# ------------------------------------------------------------------------- nonnegative pursuit

def _lambda_max(G: torch.Tensor) -> torch.Tensor:
    """The largest eigenvalue of each symmetric ``G`` [..., k, k], exactly (k <= 25 here, so this is cheap).

    A power iteration from the all-ones vector underestimates it whenever the top eigenvector is orthogonal to
    ones, e.g. two picked atoms with negative cosine (eigenvector (1, -1)/sqrt 2): the step 1/lambda is then too
    long and the accelerated gradient diverges to NaN, which the pursuit then reads as 'no atom correlates'."""
    return torch.linalg.eigvalsh(G.double())[..., -1].to(G.dtype).clamp_min(TINY)


def nnls_batched(G: torch.Tensor, c: torch.Tensor, x0: torch.Tensor | None = None,
                 iters: int = 200) -> torch.Tensor:
    """Batched ``min_x ½ xᵀGx − cᵀx, x ≥ 0`` (``G`` [B,k,k] PSD, ``c`` [B,k]) by accelerated projected gradient."""
    step = 1.0 / _lambda_max(G)[:, None]
    x = torch.zeros_like(c) if x0 is None else x0.clamp_min(0).clone()
    y, t = x.clone(), 1.0
    for _ in range(iters):
        grad = (G @ y[..., None]).squeeze(-1) - c
        x_new = (y - step * grad).clamp_min(0)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y = x_new + ((t - 1) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return x


@torch.no_grad()
def nn_pursuit(A: torch.Tensor, W: torch.Tensor, k: int = 25, chunk: int = 131072,
               nnls_iters: int = 200) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedy nonnegative pursuit with a nonnegative refit after every pick.

    ``A`` [M, d] unit atoms (bf16 is fine: used only to pick), ``W`` [B, d] unit targets (fp32).
    Returns ``share`` [B] = 1 − ‖w − v‖², ``idx`` [B, k] (−1 where the pursuit stopped early because no
    atom had a positive correlation with the residual) and coefficients ``x`` [B, k]."""
    B, _ = W.shape
    M = A.shape[0]
    dev = W.device
    W = W.float()
    idx = torch.full((B, k), -1, dtype=torch.long, device=dev)
    x = torch.zeros(B, k, device=dev)
    R = W.clone()
    rows = torch.arange(B, device=dev)
    for s in range(k):
        best_v = torch.full((B,), -float("inf"), device=dev)
        best_i = torch.full((B,), -1, dtype=torch.long, device=dev)
        Rq = R.to(A.dtype)
        for start in range(0, M, chunk):
            end = min(start + chunk, M)
            C = (Rq @ A[start:end].T).float()
            for j in idx[:, :s].T:  # never pick an atom twice
                inside = (j >= start) & (j < end)
                C[rows[inside], j[inside] - start] = -float("inf")
            v, i = C.max(dim=1)
            better = v > best_v
            best_v = torch.where(better, v, best_v)
            best_i = torch.where(better, i + start, best_i)
        live = best_v > 0
        idx[:, s] = torch.where(live, best_i, torch.full_like(best_i, -1))
        sel = idx[:, :s + 1]
        mask = (sel >= 0).float()
        S = A[sel.clamp_min(0)].float() * mask[..., None]  # [B, s+1, d]
        G = S @ S.transpose(1, 2) + torch.diag_embed(1.0 - mask)  # dead slots: identity, so x stays 0
        c = (S @ W[..., None]).squeeze(-1)
        xs = nnls_batched(G, c, x[:, :s + 1], nnls_iters) * mask
        x[:, :s + 1] = xs
        R = W - (xs[:, None, :] @ S).squeeze(1)
        if not live.any():
            break
    share = 1.0 - (R * R).sum(1) / (W * W).sum(1).clamp_min(TINY)
    return share, idx, x


def bands(share: torch.Tensor, random_share: torch.Tensor, lo: float = 0.01, hi: float = 0.99) -> tuple[torch.Tensor, float, float]:
    """Each share's band against random directions fitted with the same atoms, as the post defines them:
    +1 high (above the random 99th percentile), −1 low (below the 1st), 0 middle."""
    q_lo, q_hi = torch.quantile(random_share.float(), torch.tensor([lo, hi], device=random_share.device)).tolist()
    band = torch.zeros_like(share, dtype=torch.int8)
    band[share > q_hi] = 1
    band[share < q_lo] = -1
    return band, q_lo, q_hi


def random_units(n: int, d: int, seed: int = 0, device="cpu") -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return unit_rows(torch.randn(n, d, generator=g)).to(device)


# ------------------------------------------------------------------------- attention queries

@torch.no_grad()
def query_energy(X: torch.Tensor, Wq: torch.Tensor, g_in: torch.Tensor, n_heads: int) -> torch.Tensor:
    """``[n, heads]``: ‖W_Q^h diag(g_in) x‖² for rows of ``X`` [n, d] at a layer's input, as the post's appendix A.3
    (RMSNorm gain folded into the query weights). ``Wq`` [heads·d_head, d]."""
    y = (X * g_in) @ Wq.T
    return y.view(X.shape[0], n_heads, -1).pow(2).sum(-1)


def strongly_aligned(e_targets: list[torch.Tensor], e_random: list[torch.Tensor], q: float = 0.99) -> tuple[torch.Tensor, torch.Tensor]:
    """Per target row: how many later heads it aligns with above the ``q`` quantile of random directions (per head),
    and whether that count exceeds the ``q`` quantile of random directions' counts (the post's "strongly aligned")."""
    Et, Er = torch.cat(e_targets, 1), torch.cat(e_random, 1)
    thr = torch.quantile(Er.float(), q, dim=0)
    count_t = (Et > thr).sum(1)
    count_r = (Er > thr).sum(1)
    return count_t, count_t > torch.quantile(count_r.float(), q)


# ------------------------------------------------------------------------- readout scoring

def readout_scores(atoms: torch.Tensor, h: torch.Tensor, mu: torch.Tensor | None = None,
                   sd: torch.Tensor | None = None) -> torch.Tensor:
    """Magnitude-free scores ``atom · (h − μ)``, the form WorkspaceBench's J-lens arm of record uses
    (``(W_U J h) / ‖Jᵀ W_U[t]‖``); with ``sd``, divided per atom (a z read)."""
    x = (h if mu is None else h - mu).to(atoms.dtype)
    if atoms.is_cuda and atoms.dtype in (torch.bfloat16, torch.float16):
        # fp32 out: a bf16 result keeps ~3 significant digits, so near-tied top atoms would rank by index
        s = torch.mm(atoms, x[:, None], out_dtype=torch.float32)[:, 0]
    else:
        s = atoms.float() @ x.float()
    return s if sd is None else s / sd.clamp_min(TINY)
