"""Phase 1 tests: [[144,12,12]] code, logical operators, channel, decoder."""
import numpy as np
import pytest

from qmit import qldpc as q


@pytest.fixture(scope="module")
def code():
    Hx, Hz = q.bb_code()
    Lx, Lz = q.logical_operators(Hx, Hz)
    return Hx, Hz, Lx, Lz


def test_code_parameters(code):
    Hx, Hz, _, _ = code
    assert Hx.shape == (72, 144) and Hz.shape == (72, 144)            # n = 144
    assert not ((Hx.astype(int) @ Hz.T) % 2).any()                    # Hx Hz^T = 0 mod 2
    assert q.gf2_rank(Hx) == 66 and q.gf2_rank(Hz) == 66             # so k = 144 - 132 = 12
    assert set(Hx.sum(1)) == {6} and set(Hz.sum(1)) == {6}           # every check has weight 6


def test_logical_operators(code):
    Hx, Hz, Lx, Lz = code
    assert Lx.shape == (12, 144) and Lz.shape == (12, 144)
    assert not ((Hz.astype(int) @ Lx.T) % 2).any()                    # X logicals commute with Z checks
    assert not ((Hx.astype(int) @ Lz.T) % 2).any()
    assert np.array_equal((Lx.astype(int) @ Lz.T) % 2, np.eye(12, dtype=int))
    assert q.gf2_rank(np.vstack([Hx, Lx])) == 66 + 12                # independent of the X stabilisers
    assert q.gf2_rank(np.vstack([Hz, Lz])) == 66 + 12


def test_stabiliser_residual_flips_no_bit(code):
    Hx, Hz, Lx, _ = code
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = (rng.integers(0, 2, 72) @ Hz.astype(int)) % 2             # a random Z stabiliser
        assert not ((Lx.astype(int) @ r) % 2).any()


def _twirl(g, l):
    I, X, Y, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    AD = [np.array([[1, 0], [0, np.sqrt(1 - g)]]), np.array([[0, np.sqrt(g)], [0, 0]])]
    PD = [np.array([[1, 0], [0, np.sqrt(1 - l)]]), np.array([[0, 0], [0, np.sqrt(l)]])]
    K = [b @ a for a in AD for b in PD]
    return {n: sum(abs(np.trace(P.conj().T @ k) / 2) ** 2 for k in K) for n, P in zip("IXYZ", [I, X, Y, Z])}


@pytest.mark.parametrize("g,l", [(0.02, 0.0), (0.08, 0.0), (0.12, 0.0), (0.06, 0.1)])
def test_channel_formulas(g, l):
    p, t = q.pauli_probs(g, l), _twirl(g, l)
    for k in "IXYZ":
        assert abs(p[k] - t[k]) < 1e-12
    assert abs(q.p_z_type(g, l) - q.p_unprotected(g, l)) < 1e-15


@pytest.mark.parametrize("g,l", [(0.02, 0.0), (0.12, 0.0), (0.06, 0.1)])
def test_simulated_flip_rate_matches_p_u(g, l):
    """An unprotected bit in the X basis flips under Z or Y. Simulated rate vs p_u, 4,000,000 qubits:
    must lie within 5 standard errors (false-alarm chance about 6e-7)."""
    rng = np.random.default_rng(1)
    flips = sum(int(q.sample_paulis(rng, 10_000, 100, g, l)[1].sum()) for _ in range(4))
    n, p = 4_000_000, q.p_unprotected(g, l)
    assert abs(flips / n - p) < 5 * np.sqrt(p * (1 - p) / n)


def test_decoder_corrects_weight_one_and_two(code):
    Hx, _, Lx, _ = code
    E1 = np.eye(144, dtype=np.uint8)
    rng = np.random.default_rng(2)
    E2 = np.zeros((500, 144), np.uint8)
    for e in E2:
        e[rng.choice(144, 2, replace=False)] = 1
    for E in (E1, E2):
        flips, _ = q.decode_flips(Hx, Lx, E, prior=0.01)
        assert not flips.any()


def test_decoding_is_deterministic(code):
    Hx, _, Lx, _ = code
    rng = np.random.default_rng(3)
    _, Ez = q.sample_paulis(rng, 3000, 144, 0.12)
    a, _ = q.decode_flips(Hx, Lx, Ez, prior=q.p_z_type(0.12), workers=1, chunk=3000)
    b, _ = q.decode_flips(Hx, Lx, Ez, prior=q.p_z_type(0.12), workers=3, chunk=700)
    assert np.array_equal(a, b)
