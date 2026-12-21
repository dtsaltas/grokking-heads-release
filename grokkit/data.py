"""Modular-addition dataset with a seed-controlled, nested train/test split."""
from __future__ import annotations

import numpy as np
import torch


def make_data(p: int, frac: float, split_seed: int, device, task: str = "add", seq: str = "ab"):
    """All p*p pairs (a, b) -> label, split into train / held-out.

    task="add": label (a + b) mod p.  task="s5": label = index of a∘b in S5 (p = 120).

    The permutation depends only on (split_seed, p), so for a fixed seed the
    training sets at different fractions are nested (15% is a subset of 25%...).
    Returns dict of tensors on `device`.
    """
    a = torch.arange(p).repeat_interleave(p)      # index = a * p + b
    b = torch.arange(p).repeat(p)
    X_all = torch.stack([a, b], dim=1)
    if seq == "ab=":                               # append the '=' token (id p); the split is unchanged
        X_all = torch.cat([X_all, torch.full((p * p, 1), p, dtype=X_all.dtype)], dim=1)
    if task == "add":
        y_all = (a + b) % p
    elif task == "s5":
        assert p == 120, "s5 has 120 elements"
        from .groups import s5_table
        y_all = torch.from_numpy(s5_table().reshape(-1))         # index a * 120 + b
    else:
        raise ValueError(task)
    n = p * p
    n_train = int(round(frac * n))
    perm = np.random.default_rng(split_seed).permutation(n)
    tr = torch.from_numpy(perm[:n_train])
    te = torch.from_numpy(perm[n_train:])
    return {
        "X_all": X_all.to(device),
        "y_all": y_all.to(device),
        "X_tr": X_all[tr].to(device),
        "y_tr": y_all[tr].to(device),
        "X_te": X_all[te].to(device),
        "y_te": y_all[te].to(device),
        "n_train": n_train,
    }
