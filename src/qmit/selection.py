"""Block selection under a qubit budget.

Common rule: walk down a ranking of the blocks (ties broken at random) and protect each block whose
cost still fits in the remaining budget; a block that does not fit is skipped and the walk goes on.

Old cost (Stage 5 / 6b, superseded on 30 Nov 2026): rate-1/2 ideal code, c_i = B_i, budget rho * sum B_i,
ranking by weight (select_budget, select_budget_rows).

New cost (brief of 30 Nov 2026, DECISIONS.md D2): [[144,12,12]] code, each block needs m_i = ceil(B_i/12)
codewords of 144 qubits instead of B_i qubits, so the extra cost is c_i = 144 m_i - B_i; budget
C(rho) = rho * sum c_i. Ranking either by gain per qubit g_i / c_i with g_i = w_i (eps_u_i - eps_p_i)
("gain") or by weight w_i ("weight") (select_qubit_budget, select_qubit_budget_rows).
"""
from __future__ import annotations

import numpy as np


def ranking(w: np.ndarray, tie_rng: np.random.Generator) -> np.ndarray:
    """Indices of a flat weight vector, largest first, ties in random order."""
    tie = tie_rng.random(w.shape)
    return np.lexsort((tie, -w))


def select_greedy(score: np.ndarray, cost: np.ndarray, budget: float, tie_rng: np.random.Generator) -> np.ndarray:
    """Walk down the blocks by score (largest first, ties in random order); protect a block if its cost
    still fits in what is left of the budget, otherwise skip it and keep walking."""
    sel = np.zeros(len(score), bool)
    left = budget
    for i in ranking(score, tie_rng):
        if cost[i] <= left:
            sel[i] = True
            left -= cost[i]
    return sel


def select_budget(w: np.ndarray, B: np.ndarray, rho: float, tie_rng: np.random.Generator) -> np.ndarray:
    """Old cost: boolean selection over blocks (flat vectors w, B) under budget rho * sum(B), cost B_i."""
    return select_greedy(w, B, rho * B.sum(), tie_rng)


def select_budget_rows(W: np.ndarray, B: np.ndarray, rho: float, rows, tie_seed: int) -> np.ndarray:
    """select_budget for the images in `rows` (in that order), one tie-break generator (seeded with
    tie_seed) shared across them, as in the Stage 5 (BRISC) and Stage 6b (RSNA) capture tests.
    W: (n, ...) weights, B: (n, blocks). Returns a boolean (n, blocks) array; rows not listed stay False."""
    tie = np.random.default_rng(tie_seed)
    sel = np.zeros(B.shape, bool)
    for i in rows:
        sel[i] = select_budget(W[i].ravel(), B[i], rho, tie)
    return sel


# ---------------------------------------------------------------- new cost ([[144,12,12]] code)
CODE_N, CODE_K = 144, 12


def codewords(B: np.ndarray) -> np.ndarray:
    """m_i = ceil(B_i / 12): codewords needed to carry block i."""
    return -(-np.asarray(B, np.int64) // CODE_K)


def qubit_cost(B: np.ndarray) -> np.ndarray:
    """Extra qubits to protect block i: c_i = 144 * ceil(B_i / 12) - B_i."""
    return CODE_N * codewords(B) - np.asarray(B, np.int64)


def corruption_probs(B: np.ndarray, p_u: float, P_L: float):
    """eps_u_i = 1 - (1 - p_u)^B_i (unprotected); eps_p_i = 1 - (1 - P_L)^m_i (protected)."""
    B = np.asarray(B, np.float64)
    return 1 - (1 - p_u) ** B, 1 - (1 - P_L) ** codewords(B).astype(np.float64)


def gain(w: np.ndarray, B: np.ndarray, p_u: float, P_L: float) -> np.ndarray:
    """g_i = w_i (eps_u_i - eps_p_i)."""
    eu, ep = corruption_probs(B, p_u, P_L)
    return np.asarray(w, np.float64) * (eu - ep)


def select_qubit_budget(w: np.ndarray, B: np.ndarray, rho: float, tie_rng: np.random.Generator,
                        rule: str = "gain", p_u: float | None = None, P_L: float | None = None) -> np.ndarray:
    """New cost: budget rho * sum c_i; ranking by g_i / c_i (rule "gain") or by w_i (rule "weight")."""
    c = qubit_cost(B)
    if rule == "gain":
        score = gain(w, B, p_u, P_L) / c
    elif rule == "weight":
        score = np.asarray(w, np.float64)
    else:
        raise ValueError(rule)
    return select_greedy(score, c, rho * c.sum(), tie_rng)


def select_qubit_budget_rows(W: np.ndarray, B: np.ndarray, rho: float, rows, tie_seed: int, rule: str = "gain",
                             p_u: float | None = None, P_L: float | None = None) -> np.ndarray:
    """select_qubit_budget for the images in `rows` (in order), one tie-break generator (tie_seed) shared across them."""
    tie = np.random.default_rng(tie_seed)
    sel = np.zeros(B.shape, bool)
    for i in rows:
        sel[i] = select_qubit_budget(W[i].ravel(), B[i], rho, tie, rule, p_u, P_L)
    return sel


def select_in_order(order: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Protect blocks in the given order, skipping a block that does not fit, until the budget is used."""
    sel = np.zeros(len(cost), bool)
    left = budget
    for i in order:
        if cost[i] <= left:
            sel[i] = True
            left -= cost[i]
    return sel


def select_shuffle_rows(U: np.ndarray, B: np.ndarray, rho: float, rows) -> np.ndarray:
    """True random baseline ("shuffle", D24): for each image the blocks are taken in a uniformly random order
    (the order of the uniform numbers U[i], largest first) under the new cost and budget rho * sum c_i.
    Depends on neither weights, gamma nor a selection rule."""
    sel = np.zeros(B.shape, bool)
    for i in rows:
        c = qubit_cost(B[i])
        sel[i] = select_in_order(np.argsort(-U[i].ravel(), kind="stable"), c, rho * c.sum())
    return sel


def select_topk(w: np.ndarray, cost: np.ndarray, budget: float, tie_rng: np.random.Generator) -> np.ndarray:
    """Top-K by weight (brief): protect the highest-weight blocks in order and stop at the first block that no
    longer fits (unlike the greedy walk, which skips it and keeps going). Implemented, not used in the pilot (D45)."""
    sel = np.zeros(len(w), bool)
    left = budget
    for i in ranking(w, tie_rng):
        if cost[i] > left:
            break
        sel[i] = True
        left -= cost[i]
    return sel

