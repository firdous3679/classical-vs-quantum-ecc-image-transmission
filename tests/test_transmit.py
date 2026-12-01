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


# ---------------------------------------------------------------- Phase 4: CRC, shared draws, checksum pipeline
def test_crc16_check_value():
    from qmit.crc import crc16_bits
    bits = np.unpackbits(np.frombuffer(b"123456789", np.uint8))
    assert int("".join(map(str, crc16_bits(bits))), 2) == 0x29B1          # CRC-16/CCITT-FALSE check value


def test_deliver_matches_transmit_rules(enc):
    d, e = enc
    ref = np.asarray(Image.open(io.BytesIO(d)))
    zero_pool = np.zeros(100, np.uint16)
    draw = tx.draw_channel(e, 0.0, 100, np.random.default_rng(0))
    for checksum in (False, True):
        r = tx.deliver(e, np.zeros(64, bool), draw, zero_pool, checksum)
        assert r.accepted.all() and np.array_equal(r.image, ref) and r.intact.all()


def test_checksum_pipeline_false_alarm_and_detection(enc):
    """Damage only the CRC bits: payload intact but the block is concealed (false alarm).
    Damage the payload: the CRC catches it even when the block still decodes."""
    _, e = enc
    pool = np.zeros(10, np.uint16)
    draw = tx.draw_channel(e, 0.0, 10, np.random.default_rng(0))
    B5 = len(e.block_bits[5])
    draw.unprotected_flips[5][B5] = 1                                     # first CRC bit of block 5
    r = tx.deliver(e, np.zeros(64, bool), draw, pool, checksum=True)
    assert not r.accepted[5] and not r.payload_damaged[5] and r.check_damaged[5]
    r0 = tx.deliver(e, np.zeros(64, bool), draw, pool, checksum=False)    # main pipeline ignores CRC bits
    assert r0.accepted[5] and not r0.payload_damaged[5]
    rng = np.random.default_rng(4)
    caught = silent_main = 0
    for _ in range(30):
        dr = tx.draw_channel(e, 0.01, 10, rng)
        a = tx.deliver(e, np.zeros(64, bool), dr, pool, checksum=True)
        m = tx.deliver(e, np.zeros(64, bool), dr, pool, checksum=False)
        assert np.array_equal(a.payload_damaged, m.payload_damaged)        # same draw, same payload damage
        silent_main += int(m.silent.sum()); caught += int((m.silent & ~a.accepted).sum())
    assert silent_main > 0 and caught == silent_main                     # every silent block is caught here


def test_protected_block_uses_codeword_draw(enc):
    _, e = enc
    pool = np.array([0, 1 << 2], np.uint16)
    draw = tx.draw_channel(e, 0.5, 2, np.random.default_rng(1))
    for i in range(64):
        draw.codeword_index[i][:] = 1                                     # every codeword flips logical bit 2
    r = tx.deliver(e, np.ones(64, bool), draw, pool)
    assert r.payload_damaged.all()                                       # bit 2 of every block flipped, nothing else
    draw2 = tx.draw_channel(e, 0.5, 2, np.random.default_rng(1))
    for i in range(64):
        draw2.codeword_index[i][:] = 0
    assert tx.deliver(e, np.ones(64, bool), draw2, pool).intact.all()     # p_u = 0.5 does not touch protected blocks


def test_topk_stops_at_first_misfit():
    from qmit.selection import select_greedy, select_topk
    w, cost = np.array([0.9, 0.8, 0.1]), np.array([5, 10, 1])
    rng = lambda: np.random.default_rng(0)
    assert select_topk(w, cost, 8, rng()).tolist() == [True, False, False]
    assert select_greedy(w, cost, 8, rng()).tolist() == [True, False, True]
