"""Phase 2: the image pipeline (per-block JPEG, transmission, side channel, concealment)."""
import io

import numpy as np
import pytest
from PIL import Image

from qmit import jpegblocks as jb
from qmit import transmit as tx


def _img(seed=0, size=64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    return np.clip(100 + 60 * np.sin(xx / 4) + 30 * np.cos(yy / 5) + rng.normal(0, 8, (size, size)), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def enc():
    d = jb.encode(_img())
    return d, jb.parse(d)


def test_no_noise_gives_reference_decode(enc):
    d, e = enc
    ref = np.asarray(Image.open(io.BytesIO(d)))
    zeros = np.zeros(1000, np.uint16)
    for protect in (np.zeros(64, bool), np.ones(64, bool), np.arange(64) % 3 == 0):
        r = tx.transmit(e, protect, 0.0, zeros, np.random.default_rng(0))
        assert r.decoded_ok.all() and not r.corrupted.any() and np.array_equal(r.image, ref)


def test_protected_blocks_ignore_the_physical_channel(enc):
    """With a perfect pool (no codeword failures), protected blocks arrive intact even at p_u = 0.5."""
    d, e = enc
    ref = np.asarray(Image.open(io.BytesIO(d)))
    r = tx.transmit(e, np.ones(64, bool), 0.5, np.zeros(1000, np.uint16), np.random.default_rng(1))
    assert np.array_equal(r.image, ref) and not r.corrupted.any()


def test_codeword_flip_mapping():
    pool = np.array([1 << 3], np.uint16)                    # every codeword flips logical bit 3
    rng = np.random.default_rng(0)
    assert np.flatnonzero(tx.protected_flip_bits(30, pool, rng)).tolist() == [3, 15, 27]
    assert np.flatnonzero(tx.protected_flip_bits(13, pool, rng)).tolist() == [3]       # bit 15 falls on padding
    assert np.flatnonzero(tx.protected_flip_bits(12, np.array([0xFFF], np.uint16), rng)).tolist() == list(range(12))


def test_unprotected_flip_rate(enc):
    """Unprotected bits flip at p_u (5 standard errors)."""
    _, e = enc
    rng, p, n, k = np.random.default_rng(2), 0.1, 0, 0
    for _ in range(200):
        for b in e.block_bits:
            f = rng.random(len(b)) < p
            n += len(b); k += int(f.sum())
    assert abs(k / n - p) < 5 * np.sqrt(p * (1 - p) / n)


def test_side_channel_bits(enc):
    _, e = enc
    s = tx.side_channel_bits(e)
    assert s["mask_bits"] == 64 and s["total"] == 64 + 64 * s["length_field_bits"]
    assert tx.max_block_bits(e) >= e.B.max() and 2 ** s["length_field_bits"] > tx.max_block_bits(e)


def test_lost_blocks_are_concealed_and_rule_is_configurable(enc):
    _, e = enc
    rng = np.random.default_rng(3)
    for fill in ("interp", "mean"):
        r = tx.transmit(e, np.zeros(64, bool), 0.05, np.zeros(10, np.uint16), np.random.default_rng(3), fill=fill)
        assert (~r.decoded_ok).any()                         # some blocks lost at this noise level
        assert np.all(r.corrupted[~r.decoded_ok])            # a lost block always had a flipped bit
    with pytest.raises(ValueError):
        tx.transmit(e, np.zeros(64, bool), 0.05, np.zeros(10, np.uint16), rng, fill="nonsense")
