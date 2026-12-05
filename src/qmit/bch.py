"""Binary primitive narrow-sense BCH codes of length 255, systematic encoding, bounded-distance decoding
(Berlekamp-Massey + Chien search). Part 3 of the classical comparison (DECISIONS.md D70-D73). Not used by the main
simulation.

Field GF(256), alpha a root of x^8 + x^4 + x^3 + x^2 + 1 (0x11D). Bit i of a word = coefficient of x^i.
Systematic layout: parity at positions 0 .. n-k-1, information bit j at position n-k+j. A shortened word carries
k' < k information bits; positions n-k+k' .. n-1 are known zeros.
"""
from __future__ import annotations

import numpy as np

N, PRIM = 255, 0x11D
EXP = np.zeros(2 * N, np.int64)
LOG = np.full(256, -1, np.int64)
_x = 1
for _i in range(N):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= PRIM
EXP[N:] = EXP[:N]


def gmul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else int(EXP[LOG[a] + LOG[b]])


def gdiv(a: int, b: int) -> int:
    return 0 if a == 0 else int(EXP[(LOG[a] - LOG[b]) % N])


def cyclotomic_coset(i: int) -> list:
    c, j = [], i % N
    while j not in c:
        c.append(j)
        j = (2 * j) % N
    return c


def minimal_poly(i: int) -> np.ndarray:
    """Binary minimal polynomial of alpha^i, coefficients low -> high."""
    p = [1]
    for j in cyclotomic_coset(i):
        r = int(EXP[j])                                  # multiply p(x) by (x + alpha^j)
        q = [0] * (len(p) + 1)
        for d, c in enumerate(p):
            q[d + 1] ^= c
            q[d] ^= gmul(c, r)
        p = q
    assert all(c in (0, 1) for c in p)
    return np.array(p, np.uint8)


def poly_mul2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(len(a) + len(b) - 1, np.uint8)
    for i in np.flatnonzero(a):
        out[i:i + len(b)] ^= b
    return out


class BCH:
    def __init__(self, k: int, t: int):
        self.n, self.k, self.t = N, k, t
        g, used = np.array([1], np.uint8), set()
        for j in range(1, 2 * t + 1):
            c = min(cyclotomic_coset(j))
            if c not in used:
                used.add(c)
                g = poly_mul2(g, minimal_poly(j))
        if len(g) - 1 != N - k:
            raise ValueError(f"designed t = {t} gives n - k = {len(g) - 1}, not {N - k}")
        self.g = g
        self.r = N - k

    def encode(self, msg: np.ndarray) -> np.ndarray:
        """Systematic codeword (length n) for k' <= k information bits (shortened if k' < k)."""
        msg = np.asarray(msg, np.uint8)
        word = np.zeros(N, np.uint8)
        word[self.r:self.r + len(msg)] = msg
        rem = word.copy()                                 # remainder of x^r m(x) mod g(x)
        for d in range(N - 1, self.r - 1, -1):
            if rem[d]:
                rem[d - self.r:d + 1] ^= self.g
        word[:self.r] = rem[:self.r]
        return word

    def syndromes(self, word: np.ndarray) -> list:
        pos = np.flatnonzero(word)
        return [int(np.bitwise_xor.reduce(EXP[(pos * j) % N])) if len(pos) else 0 for j in range(1, 2 * self.t + 1)]

    def decode(self, word: np.ndarray, k_info: int | None = None):
        """Bounded-distance decoding. Returns (status, estimated error pattern):
        status 'ok' (zero syndrome), 'corrected', or 'failure' (detected: locator degree != number of roots, more
        than t errors, or a located error in a shortened position); on failure the error estimate is all zero."""
        k_info = self.k if k_info is None else k_info
        S = self.syndromes(word)
        if not any(S):
            return "ok", np.zeros(N, np.uint8)
        # Berlekamp-Massey over GF(256)
        C, B, L, m, b = [1] + [0] * (2 * self.t), [1] + [0] * (2 * self.t), 0, 1, 1
        for nn in range(2 * self.t):
            d = S[nn]
            for i in range(1, L + 1):
                d ^= gmul(C[i], S[nn - i])
            if d == 0:
                m += 1
            elif 2 * L <= nn:
                T = C[:]
                coef = gdiv(d, b)
                for i in range(len(B) - m):
                    C[i + m] ^= gmul(coef, B[i])
                L, B, b, m = nn + 1 - L, T, d, 1
            else:
                coef = gdiv(d, b)
                for i in range(len(B) - m):
                    C[i + m] ^= gmul(coef, B[i])
                m += 1
        lam = C[:L + 1]
        if L > self.t or (len(lam) and lam[-1] == 0):
            return "failure", np.zeros(N, np.uint8)
        # Chien search: position i is an error if lam(alpha^{-i}) = 0
        roots = []
        for i in range(N):
            v = 0
            for d, c in enumerate(lam):
                if c:
                    v ^= int(EXP[(LOG[c] - i * d) % N])
            if v == 0:
                roots.append(i)
        if len(roots) != L or any(p >= self.r + k_info for p in roots):
            return "failure", np.zeros(N, np.uint8)
        e = np.zeros(N, np.uint8)
        e[roots] = 1
        return "corrected", e


CODES = {131: (131, 18), 115: (115, 21), 163: (163, 12)}


def get(k: int) -> BCH:
    if k not in _CACHE:
        _CACHE[k] = BCH(*CODES[k])
    return _CACHE[k]


_CACHE: dict = {}


def residual_info_flips(code: BCH, e_info: np.ndarray, e_par: np.ndarray):
    """Information-bit flips left after decoding one (possibly shortened) codeword whose channel error is
    (e_par on the parity positions, e_info on the k' information positions). Returns (flips, outcome) with outcome
    'clean' (no error), 'corrected' (<= t errors), 'failure' (> t, detected; received bits kept) or 'miscorrected'."""
    w = int(e_info.sum() + e_par.sum())
    if w == 0:
        return np.zeros(len(e_info), np.uint8), "clean"
    if w <= code.t:
        return np.zeros(len(e_info), np.uint8), "corrected"
    e = np.zeros(N, np.uint8)
    e[:code.r] = e_par
    e[code.r:code.r + len(e_info)] = e_info
    status, est = code.decode(e, len(e_info))           # decoding depends on the syndrome only (linear code)
    if status == "failure":
        return e_info.astype(np.uint8).copy(), "failure"
    res = e ^ est
    assert not any(code.syndromes(res)), "decoder output must be a codeword"
    return res[code.r:code.r + len(e_info)], "miscorrected"
