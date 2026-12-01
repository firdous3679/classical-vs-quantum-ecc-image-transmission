"""Bivariate bicycle [[144,12,12]] code, Pauli-twirled damping channel and BP+OSD decoding (Phase 1).

Rules: brief of 30 Nov 2026 and IMPLEMENTATION_LOG.md, Phase 1. Settings: PARAMETERS.md.

Plain-English summary
- The code spreads 12 data bits over 144 qubits. Hx (66 independent checks) sees Z-type errors,
  Hz sees X-type errors.
- Each data bit sits in the X (Hadamard) basis of one logical qubit, so only Z-type errors can flip it.
  A Z-type error pattern e_z gives the syndrome s = Hx e_z (mod 2). The decoder guesses an error with
  the same syndrome; what is left over, r = e_z + guess, is harmless if it is a Z stabiliser and flips
  data bit j if r . Lx_j = 1.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

# ---------------------------------------------------------------- GF(2) linear algebra


def gf2_rref(M: np.ndarray):
    """Reduced row echelon form over GF(2). Returns (R, pivot_columns)."""
    R = (np.asarray(M) % 2).astype(np.uint8).copy()
    piv, r = [], 0
    for c in range(R.shape[1]):
        if r == R.shape[0]:
            break
        nz = np.flatnonzero(R[r:, c])
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            R[[r, p]] = R[[p, r]]
        rows = np.flatnonzero(R[:, c])
        rows = rows[rows != r]
        R[rows] ^= R[r]
        piv.append(c)
        r += 1
    return R[:r], piv


def gf2_rank(M: np.ndarray) -> int:
    return len(gf2_rref(M)[1])


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Basis (rows) of {v : M v = 0 mod 2}."""
    R, piv = gf2_rref(M)
    n = M.shape[1]
    free = [c for c in range(n) if c not in set(piv)]
    out = np.zeros((len(free), n), np.uint8)
    for k, f in enumerate(free):
        out[k, f] = 1
        for i, p in enumerate(piv):
            out[k, p] = R[i, f]
    return out


def gf2_quotient_basis(V: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Rows of V that extend the row space of S, chosen greedily in order: a basis of span(V) / span(S)."""
    basis, rank = [], gf2_rank(S)
    cur = S.copy()
    for v in V:
        test = np.vstack([cur, v])
        r = gf2_rank(test)
        if r > rank:
            basis.append(v)
            cur, rank = test, r
    return np.array(basis, np.uint8)


# ---------------------------------------------------------------- the code


def shift(n: int) -> np.ndarray:
    """Cyclic shift matrix S_n (ones at (i, i+1 mod n))."""
    return np.roll(np.eye(n, dtype=np.uint8), 1, axis=1)


def bb_code(l: int = 12, m: int = 6):
    """[[144,12,12]] bivariate bicycle code (Bravyi et al., Nature 627, 778, 2024).
    x = S_l (x) I_m, y = I_l (x) S_m; A = x^3 + y + y^2; B = y^3 + x + x^2; Hx = [A|B], Hz = [B^T|A^T]."""
    x = np.kron(shift(l), np.eye(m, dtype=np.uint8))
    y = np.kron(np.eye(l, dtype=np.uint8), shift(m))
    p = lambda M, k: np.linalg.matrix_power(M.astype(np.int64), k) % 2
    A = ((p(x, 3) + y + p(y, 2)) % 2).astype(np.uint8)
    B = ((p(y, 3) + x + p(x, 2)) % 2).astype(np.uint8)
    Hx = np.hstack([A, B]).astype(np.uint8)
    Hz = np.hstack([B.T, A.T]).astype(np.uint8)
    return Hx, Hz


def logical_operators(Hx: np.ndarray, Hz: np.ndarray):
    """Independent logical operators, paired so that Lx Lz^T = I (mod 2).
    Lx: X-type, commute with the Z checks (Hz Lx^T = 0), not X stabilisers.
    Lz: Z-type, commute with the X checks (Hx Lz^T = 0), not Z stabilisers.
    Deterministic (no randomness): greedy quotient bases, then symplectic Gram-Schmidt."""
    Lx = gf2_quotient_basis(gf2_nullspace(Hz), Hx)
    Lz = gf2_quotient_basis(gf2_nullspace(Hx), Hz)
    k = len(Lx)
    assert len(Lz) == k
    Lx, Lz = Lx.copy(), Lz.copy()
    # symplectic Gram-Schmidt: make Lx[i] . Lz[j] = delta_ij
    for i in range(k):
        # find a Z partner for Lx[i] among Lz[i:]
        j = next(j for j in range(i, k) if (Lx[i] @ Lz[j]) % 2)
        Lz[[i, j]] = Lz[[j, i]]
        for t in range(k):
            if t != i and (Lx[t] @ Lz[i]) % 2:
                Lx[t] ^= Lx[i]
            if t != i and (Lx[i] @ Lz[t]) % 2:
                Lz[t] ^= Lz[i]
    return Lx, Lz


# ---------------------------------------------------------------- channel


def pauli_probs(gamma: float, lam: float = 0.0) -> dict:
    """Pauli-twirled amplitude damping (gamma) + phase damping (lambda), one qubit."""
    s = np.sqrt((1 - gamma) * (1 - lam))
    px = py = gamma / 4
    pz = 0.5 - gamma / 4 - 0.5 * s
    return {"I": 1 - px - py - pz, "X": px, "Y": py, "Z": pz}


def p_z_type(gamma: float, lam: float = 0.0) -> float:
    """Probability that a qubit suffers a Z-type error (Z or Y)."""
    p = pauli_probs(gamma, lam)
    return p["Z"] + p["Y"]


def p_x_type(gamma: float, lam: float = 0.0) -> float:
    p = pauli_probs(gamma, lam)
    return p["X"] + p["Y"]


def p_unprotected(gamma: float, lam: float = 0.0) -> float:
    """Flip probability of one unprotected bit stored in the X basis of one physical qubit."""
    return 0.5 * (1 - np.sqrt((1 - gamma) * (1 - lam)))


def sample_paulis(rng: np.random.Generator, shots: int, n: int, gamma: float, lam: float = 0.0):
    """Independent Pauli error on every qubit. Returns (e_x, e_z) uint8 arrays (shots, n):
    e_x = 1 for X or Y, e_z = 1 for Z or Y."""
    p = pauli_probs(gamma, lam)
    u = rng.random((shots, n))
    is_x = u < p["X"]
    is_y = (u >= p["X"]) & (u < p["X"] + p["Y"])
    is_z = (u >= p["X"] + p["Y"]) & (u < p["X"] + p["Y"] + p["Z"])
    return (is_x | is_y).astype(np.uint8), (is_z | is_y).astype(np.uint8)


# ---------------------------------------------------------------- decoding

DEFAULT_DECODER = {"bp_method": "minimum_sum", "max_iter": 100, "ms_scaling_factor": 1.0,
                   "schedule": "parallel", "osd_method": "OSD_CS", "osd_order": 10}


def _decode_chunk(args):
    H, L, E, prior, settings = args
    from ldpc import BpOsdDecoder
    dec = BpOsdDecoder(H, error_rate=float(prior), **settings)
    flips = np.zeros(len(E), np.uint16)
    conv = np.ones(len(E), bool)
    weight = np.zeros(len(E), np.int16)                # weight of the decoder's guess (0 for a zero syndrome)
    iters = np.zeros(len(E), np.int16)                 # BP iterations used when BP converged, else -1
    syn = (E.astype(np.int64) @ H.T.astype(np.int64)) % 2
    w = (1 << np.arange(L.shape[0])).astype(np.uint16)
    for i in np.flatnonzero(syn.any(1)):
        guess = dec.decode(syn[i].astype(np.uint8))
        conv[i] = bool(dec.converge)
        weight[i] = int(guess.sum())
        iters[i] = int(dec.iter) if dec.converge else -1
        r = (E[i] ^ guess).astype(np.int64)
        assert not ((H.astype(np.int64) @ r) % 2).any(), "decoder output must match the syndrome"
        flips[i] = int(((L.astype(np.int64) @ r) % 2) @ w)
    for i in np.flatnonzero(~syn.any(1)):          # zero syndrome: the decoder guesses no error
        flips[i] = int(((L.astype(np.int64) @ E[i].astype(np.int64)) % 2) @ w)
    return flips, conv, weight, iters


def decode_flips(H: np.ndarray, L: np.ndarray, E: np.ndarray, prior: float, settings: dict | None = None,
                 workers: int = 1, chunk: int = 20000, details: bool = False):
    """Decode every row of E (errors of the type H detects). Returns (flips, bp_converged):
    flips[i] = bit mask over the logical operators L that the residual r = e + guess anticommutes with
    (bit j set <=> logical bit j flipped). Deterministic: the result does not depend on workers or chunk.
    bp_converged is True for a zero syndrome (nothing to decode). details=True also returns the weight
    of every guess and the BP iterations used (-1 if BP did not converge; 0 for a zero syndrome)."""
    settings = {**DEFAULT_DECODER, **(settings or {})}
    jobs = [(H, L, E[i:i + chunk], prior, settings) for i in range(0, len(E), chunk)]
    if workers == 1:
        out = [_decode_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(_decode_chunk, jobs))
    res = tuple(np.concatenate([o[k] for o in out]) for k in range(4))
    return res if details else res[:2]


def popcount16(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.uint16)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 2), axis=1).sum(1)


def pool_path(gamma: float, lam: float = 0.0, suffix: str = ""):
    """File of the codeword pool for (gamma, lambda); three decimals so 0.005 and 0.01 cannot collide (D46)."""
    from .utils import OUTPUTS
    return OUTPUTS / "qldpc" / f"pool_g{gamma:.3f}_l{lam:.3f}{suffix}.npz"


def load_pool(gamma: float, lam: float = 0.0) -> np.ndarray:
    """12-bit flip patterns (uint16) of the 1,000,000 Z-type codewords for (gamma, lambda)."""
    return np.load(pool_path(gamma, lam))["flips_z"]

