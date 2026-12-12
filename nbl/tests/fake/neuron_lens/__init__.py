"""A fake Neuron Lens for smoke tests: 6 layers, d=32, f=16, V=100, 4 heads of 8."""
import torch
N, D, F, V, H = 6, 32, 16, 100, 4


def rnd(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))
