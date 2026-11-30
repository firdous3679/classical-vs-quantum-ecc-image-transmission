import io

import numpy as np
import pytest
from PIL import Image

from qmit import jpegblocks as jb


def _img(seed=0, size=32):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    return np.clip(100 + 60 * np.sin(xx / 3) + rng.normal(0, 10, (size, size)), 0, 255).astype(np.uint8)


def test_restart_markers_do_not_change_pixels():
    a = _img()
    b1 = io.BytesIO(); Image.fromarray(a, "L").save(b1, "JPEG", quality=75)
    plain = np.asarray(Image.open(b1))
    rst = np.asarray(Image.open(io.BytesIO(jb.encode(a))))
    assert np.array_equal(plain, rst)


def test_own_decoder_equals_libjpeg_exactly():
    """With the islow IDCT, an error-free decode equals Pillow's (libjpeg-turbo) decode bit for bit.
    The float IDCT stays within one grey level."""
    for seed in range(5):
        a = _img(seed)
        d = jb.encode(a)
        e = jb.parse(d)
        mine, ok = jb.decode_image(e)
        ref = np.asarray(Image.open(io.BytesIO(d)))
        assert ok.all() and np.array_equal(mine, ref)
        flt, _ = jb.decode_image(e, idct="float")
        assert np.abs(flt.astype(int) - ref).max() <= 1
        assert len(e.block_bits) == 16 and (e.B > 0).all()


def test_noise_free_decode_equals_reference_on_pneumoniamnist():
    """Brief, Phase 2: with no noise, the decoded image equals the reference JPEG decode (all 624 test images)."""
    pytest.importorskip("qmit.data.pneumonia")
    from qmit.data.datasets import load_split_arrays
    x, _ = load_split_arrays("pneumoniamnist", 64)["folds"]["test"]
    for im in x:
        d = jb.encode(im)
        mine, ok = jb.decode_image(jb.parse(d))
        assert ok.all() and np.array_equal(mine, np.asarray(Image.open(io.BytesIO(d))))


def test_corrupted_blocks_match_libjpeg_where_they_decode():
    """Flip payload bits (p = 0.03), rebuild a valid file, decode it with Pillow. Every block our decoder accepts
    must equal libjpeg's pixels exactly (this also checks the range limiting on out-of-range coefficients)."""
    rng = np.random.default_rng(7)
    compared = 0
    for seed in range(30):
        a = _img(seed)
        d = jb.encode(a)
        e = jb.parse(d)
        bits = [b ^ (rng.random(len(b)) < 0.03).astype(np.uint8) for b in e.block_bits]
        mine, ok = jb.decode_image(e, bits)
        ref = np.asarray(Image.open(io.BytesIO(jb.rebuild_jpeg(d, e, bits))).convert("L"))
        for b in np.flatnonzero(ok):
            r, c = divmod(b, 4)
            assert np.array_equal(mine[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8], ref[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8])
            compared += 1
    assert compared > 100


def test_padding_is_short_ones():
    e = jb.parse(jb.encode(_img(2)))
    for p in e.pad_bits:
        assert len(p) < 8 and p.all()


def test_corruption_stays_inside_its_block():
    a = _img(3)
    e = jb.parse(jb.encode(a))
    clean, _ = jb.decode_image(e)
    bits = [b.copy() for b in e.block_bits]
    bits[5] = 1 - bits[5]                      # flip every bit of block 5
    out, ok = jb.decode_image(e, bits)
    diff = np.abs(out.astype(int) - clean) > 0
    r, c = divmod(5, 4)
    outside = diff.copy(); outside[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = False
    assert not outside.any()
    assert ok[np.arange(16) != 5].all()
