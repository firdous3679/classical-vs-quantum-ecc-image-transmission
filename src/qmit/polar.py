"""Polar codes on the binary symmetric channel (POLAR_PLAN.md, DECISIONS.md D90).

Conventions
- Generator G_N = F^{(x)m}, F = [[1, 0], [1, 1]], natural order (no bit reversal); x = u G_N over GF(2).
  Recursively, for u = [u1 | u2] (halves): x = [enc(u1) xor enc(u2) | enc(u2)].
- Construction: Bhattacharyya parameters for a BSC with design flip probability p_d. Z0 = 2 sqrt(p_d (1 - p_d)).
  The bits of index i, most significant first, choose Z -> 2Z - Z^2 (bit 0) or Z -> Z^2 (bit 1). The K indices with the
  smallest Z carry information (ties by lower index); the rest are frozen to 0.
- Payload order: information bits in increasing index order.
- LLR of a received bit y: (1 - 2y) ln((1 - p) / p), with the true channel p.
- Check-node update: exact, f(a, b) = 2 atanh(tanh(a/2) tanh(b/2)). Variable-node update: g(a, b, s) = b + (1 - 2s) a.
- SC: hard decision on each information bit, u = 1 if LLR < 0, u = 0 if LLR >= 0 (a tie decides 0).
- SCL (Tal-Vardy, LLR path metric of Balatsoukas-Stimming et al. 2015, exact f, no CRC): a decision u on a leaf with LLR l
  adds |l| to the path metric if u disagrees with the hard decision of l (l < 0 -> 1, l >= 0 -> 0), else 0. At each
  information bit the 2L children are ranked by metric (stable sort; ties keep the earlier child, u = 0 before u = 1,
  lower list index first) and the best L are kept. The output is the path with the smallest final metric (ties: lowest
  list index). With L = 1 this is SC exactly.
All decoders are batched over codewords (numpy).
"""
import numpy as np


# ---------------------------------------------------------------- construction and encoding

def bhattacharyya(N: int, p_design: float) -> np.ndarray:
    m = int(np.log2(N))
    assert 1 << m == N
    z = np.full(N, 2.0 * np.sqrt(p_design * (1.0 - p_design)))
    idx = np.arange(N)
    for lev in range(m - 1, -1, -1):                       # most significant bit first
        bit = (idx >> lev) & 1
        z = np.where(bit == 0, 2 * z - z * z, z * z)
    return z


def info_set(N: int, K: int, p_design: float) -> np.ndarray:
    z = bhattacharyya(N, p_design)
    order = np.lexsort((np.arange(N), z))                 # smallest Z first, ties by lower index
    return np.sort(order[:K])


def encode(u: np.ndarray) -> np.ndarray:
    """u: (..., N) in {0,1} -> x = u G_N (natural order)."""
    x = np.array(u, dtype=np.uint8, copy=True)
    N = x.shape[-1]
    h = N // 2
    while h >= 1:
        # combine blocks of size 2h: first half ^= second half
        x = x.reshape(*x.shape[:-1], N // (2 * h), 2, h)
        x[..., 0, :] ^= x[..., 1, :]
        x = x.reshape(*x.shape[:-3], N)
        h //= 2
    return x


class PolarCode:
    def __init__(self, N: int, K: int, p_design: float):
        self.N, self.K, self.p_design = N, K, p_design
        self.info = info_set(N, K, p_design)
        self.frozen = np.ones(N, bool)
        self.frozen[self.info] = False

    def encode(self, msg: np.ndarray) -> np.ndarray:
        """msg: (B, K) -> codewords (B, N)."""
        u = np.zeros((msg.shape[0], self.N), np.uint8)
        u[:, self.info] = msg
        return encode(u)

    def decode_sc(self, llr: np.ndarray) -> np.ndarray:
        """llr: (B, N) -> estimated messages (B, K)."""
        u = np.zeros(llr.shape, np.uint8)
        _sc(llr.astype(np.float64), self.frozen, 0, u)
        return u[:, self.info]

    def decode_scl(self, llr: np.ndarray, L: int) -> np.ndarray:
        B, N = llr.shape
        st = _SCLState(B, L)
        lam = np.repeat(llr.astype(np.float64)[:, None, :], L, axis=1)
        x, _ = _scl(lam, self.frozen, 0, st)
        best = np.argmin(st.pm, axis=1)                     # ties: lowest list index
        u = encode(x[np.arange(B), best])                   # G_N is its own inverse: u = x G_N
        return u[:, self.info]


def f_exact(a, b):
    t = np.tanh(a / 2) * np.tanh(b / 2)
    t = np.clip(t, -1 + 1e-15, 1 - 1e-15)
    return 2 * np.arctanh(t)


# ---------------------------------------------------------------- SC

def _sc(llr, frozen, off, u):
    """Decode the sub-code at positions off..off+n-1 of u; returns its re-encoded codeword (B, n)."""
    n = llr.shape[1]
    if n == 1:
        if frozen[off]:
            d = np.zeros((llr.shape[0], 1), np.uint8)
        else:
            d = (llr < 0).astype(np.uint8)
        u[:, off:off + 1] = d
        return d
    h = n // 2
    a, b = llr[:, :h], llr[:, h:]
    x1 = _sc(f_exact(a, b), frozen, off, u)
    x2 = _sc(b + (1 - 2 * x1.astype(np.float64)) * a, frozen, off + h, u)
    return np.concatenate([x1 ^ x2, x2], axis=1)


# ---------------------------------------------------------------- SCL

class _SCLState:
    def __init__(self, B, L):
        self.B, self.L = B, L
        self.pm = np.full((B, L), np.inf)
        self.pm[:, 0] = 0.0                                  # one active path at the start
        self.rows = np.arange(B)[:, None]


def _scl(lam, frozen, off, st):
    """lam: (B, L, n) LLRs of the current lists. Returns (x (B, L, n), perm (B, L)): the re-encoded sub-codeword of
    each surviving list and, for each surviving list, the index of the list it descends from at call time."""
    B, L, n = lam.shape
    rows = st.rows
    if n == 1:
        l = lam[:, :, 0]
        hard = (l < 0)
        if frozen[off]:
            st.pm = st.pm + np.where(hard, np.abs(l), 0.0)
            return np.zeros((B, L, 1), np.uint8), np.broadcast_to(np.arange(L), (B, L))
        pm0 = st.pm + np.where(hard, np.abs(l), 0.0)          # child u = 0
        pm1 = st.pm + np.where(hard, 0.0, np.abs(l))          # child u = 1
        cand = np.concatenate([pm0, pm1], axis=1)             # (B, 2L): [u=0 of lists 0..L-1, u=1 of lists 0..L-1]
        sel = np.argsort(cand, axis=1, kind="stable")[:, :L]
        parent = sel % L
        bit = (sel // L).astype(np.uint8)
        st.pm = np.take_along_axis(cand, sel, axis=1)
        return bit[:, :, None], parent
    h = n // 2
    a, b = lam[:, :, :h], lam[:, :, h:]
    x1, p1 = _scl(f_exact(a, b), frozen, off, st)
    a, b = a[rows, p1], b[rows, p1]
    x2, p2 = _scl(b + (1 - 2 * x1.astype(np.float64)) * a, frozen, off + h, st)
    x1 = x1[rows, p2]
    perm = p1[rows, p2]
    return np.concatenate([x1 ^ x2, x2], axis=2), perm
