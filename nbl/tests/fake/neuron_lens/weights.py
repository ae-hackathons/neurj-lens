from neuron_lens import D, V, H, rnd


def tensors(model_id, names, revision=None):
    out = {}
    for n in names:
        if n == "lm_head.weight":
            out[n] = rnd(V, D, seed=1)
        elif n.endswith("q_proj.weight"):
            out[n] = rnd(H * 8, D, seed=40 + int(n.split(".")[2]))
        elif n.endswith("k_proj.weight"):
            out[n] = rnd(2 * 8, D, seed=60 + int(n.split(".")[2]))
    return out
