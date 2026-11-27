"""Block selection under a qubit budget (rules: IMPLEMENTATION_LOG.md, Stage 5).

Budget C(rho) = rho * sum_i B_i for a rate-1/2 code; protecting block i costs c_i = B_i.
Walk down the blocks in order of weight (ties broken at random) and add each block whose
cost still fits in the remaining budget; a block that does not fit is skipped.
"""
from __future__ import annotations

import numpy as np


def ranking(w: np.ndarray, tie_rng: np.random.Generator) -> np.ndarray:
    """Indices of a flat weight vector, largest first, ties in random order."""
    tie = tie_rng.random(w.shape)
    return np.lexsort((tie, -w))


def select_budget(w: np.ndarray, B: np.ndarray, rho: float, tie_rng: np.random.Generator) -> np.ndarray:
    """Boolean selection over blocks (flat vectors w, B) under budget rho * sum(B)."""
    budget = rho * B.sum()
    sel = np.zeros(len(w), bool)
    left = budget
    for i in ranking(w, tie_rng):
        if B[i] <= left:
            sel[i] = True
            left -= B[i]
    return sel


def select_budget_rows(W: np.ndarray, B: np.ndarray, rho: float, rows, tie_seed: int) -> np.ndarray:
    """select_budget for the images in `rows` (in that order), one tie-break generator (seeded with
    tie_seed) shared across them, as in the Stage 5 (BRISC) and Stage 6b (RSNA) capture tests.
    W: (n, ...) weights, B: (n, blocks). Returns a boolean (n, blocks) array; rows not listed stay False."""
    tie = np.random.default_rng(tie_seed)
    sel = np.zeros(B.shape, bool)
    for i in rows:
        sel[i] = select_budget(W[i].ravel(), B[i], rho, tie)
    return sel
