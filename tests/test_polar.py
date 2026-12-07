"""Polar encoder, SC and SCL decoders (POLAR_PLAN.md 7a, DECISIONS.md D90)."""
import itertools

import numpy as np
import pytest

from qmit import polar
from qmit.qldpc import p_unprotected

P_D = p_unprotected(0.12)


def llr_of(y, p):
    return (1 - 2 * y.astype(np.float64)) * np.log((1 - p) / p)


def noisy(code, B, p, rng):
    m = rng.integers(0, 2, (B, code.K)).astype(np.uint8)
    y = code.encode(m) ^ (rng.random((B, code.N)) < p).astype(np.uint8)
    return m, y


# ---------------------------------------------------------------- encoder and construction

@pytest.mark.parametrize("N", [2, 8, 64, 256])
def test_encoder_linear_and_involution(N):
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, (2, 50, N)).astype(np.uint8)
    assert np.array_equal(polar.encode(a ^ b), polar.encode(a) ^ polar.encode(b))
    assert np.array_equal(polar.encode(polar.encode(a)), a)


def test_encoder_matches_kronecker_matrix():
    F = np.array([[1, 0], [1, 1]], np.uint8)
    G = np.array([[1]], np.uint8)
    for _ in range(4):
        G = np.kron(G, F)
    u = np.random.default_rng(1).integers(0, 2, (30, 16)).astype(np.uint8)
    assert np.array_equal(polar.encode(u), (u @ G) % 2)


@pytest.mark.parametrize("N,K", [(64, 21), (256, 85), (1024, 341)])
def test_construction(N, K):
    z = polar.bhattacharyya(N, P_D)
    assert z.min() >= 0 and z.max() <= 1
    info = polar.info_set(N, K, P_D)
    assert len(info) == K == len(set(info.tolist()))
    assert z[info].max() <= np.delete(z, info).min()
    assert N - 1 in info                                    # the last index is the best channel


# ---------------------------------------------------------------- noiseless round trip

@pytest.mark.parametrize("N,K", [(8, 4), (64, 21), (64, 40), (256, 85), (1024, 341)])
def test_noiseless_round_trip(N, K):
    code = polar.PolarCode(N, K, P_D)
    rng = np.random.default_rng(2)
    m = rng.integers(0, 2, (40, K)).astype(np.uint8)
    llr = llr_of(code.encode(m), P_D)
    assert np.array_equal(code.decode_sc(llr), m)
    assert np.array_equal(code.decode_scl(llr, 8), m)


# ---------------------------------------------------------------- known behaviour on simple codes

def test_no_frozen_bits_sc_is_hard_decision():
    code = polar.PolarCode(16, 16, P_D)
    y = np.random.default_rng(3).integers(0, 2, (200, 16)).astype(np.uint8)
    assert np.array_equal(code.decode_sc(llr_of(y, 0.1)), polar.encode(y))


def test_n4_single_info_bit_is_repetition_majority():
    code = polar.PolarCode(4, 1, P_D)
    assert code.info.tolist() == [3]                       # row 3 of G_4 is 1111: repetition-4
    y = np.array(list(itertools.product([0, 1], repeat=4)), np.uint8)
    w = y.sum(1)
    expect = (w > 2).astype(np.uint8)                       # 2-2 ties: LLR sum exactly 0 -> 0
    for dec in (code.decode_sc, lambda l: code.decode_scl(l, 8)):
        assert np.array_equal(dec(llr_of(y, 0.1))[:, 0], expect)


def test_n2_hand_computed():
    # N = 2, info = {1}: x = (u1, u1). LLR(u1) = l0 + l1 (u0 frozen 0).
    code = polar.PolarCode(2, 1, P_D)
    assert code.info.tolist() == [1]
    llr = np.array([[2.0, -1.0], [-2.0, 1.0], [-0.5, -0.5], [0.3, -0.3]])
    assert code.decode_sc(llr)[:, 0].tolist() == [0, 1, 1, 0]
    # N = 2, info = {0, 1}: x = (u0 xor u1, u1); received hard (0, 1) gives u = (1, 1).
    code2 = polar.PolarCode(2, 2, P_D)
    l = np.array([[2.0, -1.0]])                             # x = (0, 1) -> u = (1, 1)
    assert code2.decode_sc(l).tolist() == [[1, 1]]


def test_f_exact():
    a, b = np.array([1.0, -2.0, 0.0, 3.0]), np.array([2.0, 1.0, 5.0, -3.0])
    want = 2 * np.arctanh(np.tanh(a / 2) * np.tanh(b / 2))
    assert np.allclose(polar.f_exact(a, b), want)
    assert np.all(np.sign(polar.f_exact(a, b)) == np.sign(a) * np.sign(b))


# ---------------------------------------------------------------- decoders that must agree

@pytest.mark.parametrize("N,K,p", [(64, 21, 0.03), (256, 85, 0.05), (1024, 341, 0.04), (64, 40, 0.06)])
def test_scl_list1_equals_sc(N, K, p):
    code = polar.PolarCode(N, K, P_D)
    _, y = noisy(code, 300, p, np.random.default_rng(4))
    llr = llr_of(y, p)
    assert np.array_equal(code.decode_scl(llr, 1), code.decode_sc(llr))


@pytest.mark.parametrize("N,K,p", [(8, 3, 0.15), (16, 5, 0.12), (16, 4, 0.2), (32, 5, 0.12)])
def test_scl_full_list_is_maximum_likelihood(N, K, p):
    code = polar.PolarCode(N, K, P_D)
    rng = np.random.default_rng(5)
    _, y = noisy(code, 400, p, rng)
    msgs = np.array(list(itertools.product([0, 1], repeat=K)), np.uint8)
    C = code.encode(msgs)                                    # all 2^K codewords
    dmin = (y[:, None, :] ^ C[None]).sum(2).min(1)
    m_hat = code.decode_scl(llr_of(y, p), 2 ** K)
    d_hat = (y ^ code.encode(m_hat)).sum(1)
    assert np.array_equal(d_hat, dmin)

