from neuron_lens import D, F, rnd


def directions(model_id, layer, dev="cpu"):
    return {"gate": rnd(F, D, seed=10 + layer), "up": rnd(F, D, seed=20 + layer), "write": rnd(D, F, seed=30 + layer)}
