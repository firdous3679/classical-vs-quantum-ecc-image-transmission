"""BCH(255, k) codes of Part 3 (DECISIONS.md D70-D73): parameters, encoder, bounded-distance decoder."""
import numpy as np
import pytest

from qmit import bch


@pytest.mark.parametrize("k,t", [(131, 18), (115, 21), (163, 12)])
def test_parameters(k, t):
    c = bch.get(k)
    assert len(c.g) - 1 == 255 - k and c.t == t
    with pytest.raises(ValueError):                    # one more designed error would change k (t is the largest)
        bch.BCH(k, t + 1)


@pytest.mark.parametrize("k", [131, 115, 163])
def test_encoder_gives_codewords(k):
    c = bch.get(k)
    rng = np.random.default_rng(0)
    for kk in (k, 40):                                 # full length and shortened
        w = c.encode(rng.integers(0, 2, kk))
        assert not any(c.syndromes(w))


@pytest.mark.parametrize("k", [131, 115, 163])
def test_corrects_up_to_t(k, n_patterns=300):
    c = bch.get(k)
    rng = np.random.default_rng(1)
    for i in range(n_patterns):
        kk = k if i % 2 else int(rng.integers(1, k))
        m = rng.integers(0, 2, kk).astype(np.uint8)
        w = c.encode(m)
        e = np.zeros(255, np.uint8)
        valid = np.r_[np.arange(c.r), c.r + np.arange(kk)]
        e[rng.choice(valid, int(rng.integers(1, c.t + 1)), replace=False)] = 1
        st, est = c.decode(w ^ e, kk)
        assert st == "corrected" and np.array_equal(est, e)


def test_beyond_t_detect_or_miscorrect():
    c = bch.get(163)
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(200):
        e_par = (rng.random(c.r) < 0.12).astype(np.uint8)
        e_inf = (rng.random(163) < 0.12).astype(np.uint8)
        if e_par.sum() + e_inf.sum() <= c.t:
            continue
        res, out = bch.residual_info_flips(c, e_inf, e_par)
        seen.add(out)
        if out == "failure":
            assert np.array_equal(res, e_inf)
    assert "failure" in seen
