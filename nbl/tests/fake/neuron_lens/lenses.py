import torch


def load_fits(paths, lens, model_id=None):
    saved = torch.load(paths[0], weights_only=False)
    return [saved["meta"]], saved


def means(acc, meta, target, half=None):
    return acc[target]
