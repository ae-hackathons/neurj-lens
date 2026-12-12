import numpy as np
import torch
from scipy.optimize import nnls

from nbl import core


def atoms(M=500, d=64, seed=0):
    return core.random_units(M, d, seed)


def test_nnls_matches_scipy():
    g = torch.Generator().manual_seed(1)
    for _ in range(5):
        S = torch.randn(6, 30, generator=g)
        w = torch.randn(30, generator=g)
        G, c = (S @ S.T)[None], (S @ w)[None]
        x = core.nnls_batched(G, c, iters=2000)[0].numpy()
        ref, _ = nnls(S.T.numpy().astype(np.float64), w.numpy().astype(np.float64))
        assert np.allclose(x, ref, atol=1e-3), (x, ref)


def test_pursuit_recovers_sparse_positive_mix():
    A = atoms()
    w = core.unit_rows((0.7 * A[3] + 0.5 * A[100] + 0.2 * A[400])[None])
    share, idx, x = core.nn_pursuit(A, w, k=25)
    assert share.item() > 0.999
    assert {3, 100, 400} <= set(idx[0].tolist())


def test_refit_is_optimal_on_chosen_support():
    A = atoms(seed=2)
    W = core.random_units(4, 64, seed=3)
    share, idx, _ = core.nn_pursuit(A, W, k=10, nnls_iters=1000)
    for b in range(4):
        sup = [i for i in idx[b].tolist() if i >= 0]
        coef, resid = nnls(A[sup].T.double().numpy(), W[b].double().numpy())
        assert abs((1 - resid ** 2) - share[b].item()) < 2e-3


def test_chunking_and_no_repeats():
    A = atoms(seed=4)
    W = core.random_units(8, 64, seed=5)
    s1, i1, _ = core.nn_pursuit(A, W, k=12, chunk=37)
    s2, i2, _ = core.nn_pursuit(A, W, k=12, chunk=10**6)
    assert torch.equal(i1, i2) and torch.allclose(s1, s2, atol=1e-5)
    for row in i1.tolist():
        live = [i for i in row if i >= 0]
        assert len(live) == len(set(live))


def test_stops_when_nothing_correlates_positively():
    A = core.unit_rows(torch.rand(50, 16))          # all atoms in the positive orthant
    w = -core.unit_rows(torch.rand(1, 16))          # target in the negative orthant
    share, idx, _ = core.nn_pursuit(A, w, k=5)
    assert (idx == -1).all() and abs(share.item()) < 1e-6


def test_random_targets_share_below_sparse_targets():
    A = atoms(M=2000, d=128, seed=6)
    R = core.random_units(64, 128, seed=7)
    sr, _, _ = core.nn_pursuit(A, R, k=25)
    sparse = core.unit_rows(A[:64] + A[64:128])
    ss, _, _ = core.nn_pursuit(A, sparse, k=25)
    assert sr.max() < 0.95 and ss.min() > 0.999  # random directions still score high in low d: always compare to random


def test_pull_back_equals_transported_cosine():
    g = torch.Generator().manual_seed(8)
    K = torch.randn(32, 32, generator=g)
    p = torch.randn(5, 32, generator=g)
    h = torch.randn(32, generator=g)
    a = core.pull_back(p, K)
    ref = (p @ (K @ h)) / (p @ K).norm(dim=1)
    assert torch.allclose(a @ h, ref, atol=1e-4)
    assert torch.allclose(core.pull_back(p, None), core.unit_rows(p))


def test_pole_rows_and_writes():
    gate, up = torch.randn(3, 8), torch.randn(3, 8)
    lobe = torch.tensor([1., -1., 1., 1., -1., 1.])
    r = core.pole_read_rows(gate, up, lobe)
    a, b = core.unit_rows(gate), core.unit_rows(up)
    assert torch.allclose(r[0], a[0] + b[0]) and torch.allclose(r[3], a[0] - b[0])
    assert torch.allclose(r[1], -b[1]) and torch.allclose(r[4], b[1])
    down = torch.randn(8, 3)
    w = core.pole_writes(down)
    assert torch.allclose(w[1], core.unit_rows(down.T)[1]) and torch.allclose(w[4], -w[1])


def test_bands():
    rnd = torch.linspace(0, 1, 1001)
    band, lo, hi = core.bands(torch.tensor([0.0, 0.5, 0.995]), rnd)
    assert band.tolist() == [-1, 0, 1] and abs(lo - 0.01) < 1e-6 and abs(hi - 0.99) < 1e-6


def test_query_alignment():
    d, H, dh = 16, 4, 4
    Wq = torch.zeros(H * dh, d)
    Wq[:dh, :dh] = torch.eye(dh)                    # head 0 reads coordinates 0..3
    g = torch.ones(d)
    target = torch.zeros(1, d); target[0, 0] = 1.0
    rnd = core.random_units(4096, d, seed=9)
    et, er = core.query_energy(target, Wq, g, H), core.query_energy(rnd, Wq, g, H)
    count, strong = core.strongly_aligned([et], [er])
    assert count.item() == 1 and bool(strong.item())


def test_head_read_rows_span_the_head():
    g = torch.Generator().manual_seed(11)
    H, dh, d, r = 3, 4, 16, 2
    W = torch.zeros(H * dh, d)
    for h in range(H):  # head h reads a rank-2 subspace
        W[h * dh:(h + 1) * dh] = torch.randn(dh, 2, generator=g) @ torch.randn(2, d, generator=g)
    gain = torch.rand(d, generator=g) + 0.5
    V = core.head_read_rows(W, gain, H, r)
    assert V.shape == (H, r, d)
    for h in range(H):
        M = W[h * dh:(h + 1) * dh] * gain
        assert torch.allclose(M @ V[h].T @ V[h], M, atol=1e-4)   # the top-r rows span what the head reads
    S = core.signed(V)
    assert S.shape == (2 * H * r, d) and torch.allclose(S[H * r + 3], -S[3])
    assert [core.signed_unit(i, H, r) for i in range(2 * H * r)] == [0, 0, 1, 1, 2, 2] * 2


def test_readout_scores_keep_fp32_precision():
    g = torch.Generator().manual_seed(0)
    atoms = torch.nn.functional.normalize(torch.randn(500, 64, generator=g), dim=1).to(torch.bfloat16)
    h = 300 * torch.randn(64, generator=g)
    s = core.readout_scores(atoms, h)
    assert s.dtype == torch.float32
    assert len(set(s.tolist())) > 490   # a bf16 result has ~256 values per octave: many exact ties
    ref = atoms.float() @ h.to(torch.bfloat16).float()
    assert torch.allclose(s, ref, rtol=1e-5, atol=1e-3)


def test_nnls_anticorrelated_pair_does_not_diverge():
    # the top eigenvector (1, -1)/sqrt 2 is orthogonal to ones: a power iteration from ones found 0.59, not 1.41
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([-0.41, (1 - 0.41 ** 2) ** 0.5, 0.0])
    S = torch.stack([a, b])
    w = torch.nn.functional.normalize(torch.tensor([0.3, 0.9, 0.2]), dim=0)
    x = core.nnls_batched((S @ S.T)[None], (S @ w)[None], iters=200)[0]
    ref, _ = nnls(S.T.double().numpy(), w.double().numpy())
    assert torch.isfinite(x).all() and np.allclose(x.numpy(), ref, atol=1e-4)


def test_lambda_max_is_exact():
    g = torch.Generator().manual_seed(1)
    S = torch.randn(64, 6, 9, generator=g)
    G = S @ S.transpose(1, 2)
    assert torch.allclose(core._lambda_max(G), torch.linalg.eigvalsh(G)[..., -1], rtol=1e-5)
