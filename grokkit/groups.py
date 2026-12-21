"""Group tables (numpy only, so they are testable without torch)."""
from __future__ import annotations

import itertools

import numpy as np


def s5_table() -> np.ndarray:
    """Composition table of the symmetric group S5.

    Elements are the 120 permutations of (0..4) in lexicographic order (index 0 is the
    identity). Entry [a, b] is the index of a∘b, defined as i -> a[b[i]]. Non-commutative.
    """
    perms = np.array(list(itertools.permutations(range(5))))          # 120 x 5
    w = 5 ** np.arange(5)
    lookup = np.full(5 ** 5, -1, dtype=np.int64)
    lookup[(perms * w).sum(1)] = np.arange(len(perms))
    comp = np.empty((120, 120), dtype=np.int64)
    for a in range(120):
        res = perms[a][perms]                                          # row b: a[b[i]]
        comp[a] = lookup[(res * w).sum(1)]
    return comp
