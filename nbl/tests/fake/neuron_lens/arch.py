from types import SimpleNamespace
import torch
from neuron_lens import N, D, H


def text_config(model_id):
    return SimpleNamespace(num_hidden_layers=N, num_attention_heads=H, num_key_value_heads=2, hidden_size=D)


def final_scale(model_id, dev="cpu"):
    return torch.ones(D) * 1.5
