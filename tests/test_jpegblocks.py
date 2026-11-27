import io

import numpy as np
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


def test_own_decoder_matches_libjpeg_within_one_level():
    a = _img(1)
    d = jb.encode(a)
    e = jb.parse(d)
    mine, ok = jb.decode_image(e)
    ref = np.asarray(Image.open(io.BytesIO(d)))
    assert ok.all() and np.abs(mine.astype(int) - ref).max() <= 1
    assert len(e.block_bits) == 16 and (e.B > 0).all()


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
