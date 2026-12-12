import torch

from nbl import gate


def test_pole_acts_order_and_sign():
    act = torch.tensor([[2.0, -3.0]])
    assert gate.pole_acts(act).tolist() == [[2.0, -3.0, -2.0, 3.0]]


def test_unusual_and_flat_index_pick_the_right_pole():
    # two later layers, f = 2: layer 5 neuron 1 fires negatively (its - pole), layer 6 neuron 0 positively
    acts = {5: torch.tensor([[0.1, -4.0]]), 6: torch.tensor([[3.0, 0.0]])}
    q = {5: torch.tensor([1.0, 1.0, 2.0, 2.0]), 6: torch.tensor([1.5, 1.0, 1.0, 1.0])}
    u = gate.unusual(acts, q, [5, 6])
    assert u.shape == (1, 8)
    # atoms: (layer 5, row 3 = - pole of neuron 1), (layer 6, row 0 = + pole of neuron 0), (layer 5, row 1)
    idx = gate.flat_index(torch.tensor([5, 6, 5]), torch.tensor([3, 0, 1]), [5, 6], 4)
    got = u[0, idx].tolist()
    assert got == [2.0, 2.0, -4.0]  # 4/2 and 3/1.5 fired; the + pole of a negative activation did not


def test_lines_dedup_skip_and_cut():
    texts = ["a", "a", "", "b", "c", "d"]
    keep = [True, True, True, False, True, True]
    assert gate.lines([0, 1, 2, 3, 4, 5], texts, 2, keep) == (["a", "c"], [0, 4])
    assert gate.lines([5, 4], texts, 10) == (["d", "c"], [5, 4])


def test_picks_gate_the_forecast_pool_and_rank_fired_by_activation():
    texts = ["a", "b", "c", "d", "e"]
    s = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])       # forecast order a b c d e
    r999 = torch.tensor([0.5, 2.0, 1.0, 0.1, 9.0])    # b, c and e fired; e most strongly
    r99 = torch.tensor([1.5, 3.0, 1.5, 0.9, 20.0])
    got = gate.picks(s, r999, r99, texts, pool=4, k=10)
    assert got["NeuronsOnlyFit"][0] == ["a", "b", "c", "d"]
    assert got["GatedFit"][0] == ["b", "c"]            # e fired but is outside the forecast pool
    assert got["GatedFitQ99"][0] == ["a", "b", "c"]
    assert got["FiredOnly"][0] == ["e", "b", "c"]      # no forecast: by act / q999
