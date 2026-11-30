"""Per-block baseline JPEG for the transmission pipeline.

Each greyscale image is JPEG-encoded (quality 75) with a restart marker after
every 8x8 block. A restart marker resets the DC prediction, so every block's bits
can be decoded on their own, and an error in one block cannot spread to another.

In plain words, how B_i is measured: JPEG turns each 8x8 block into a short string
of variable-length (Huffman) codes: one for the block's average brightness (DC),
then codes for its detail (AC coefficients), ending with an "end of block" code.
We read the file, cut the coded data at each restart marker, undo JPEG's byte
stuffing, and decode the block with the file's own code tables. B_i is the number
of bits the decoder used. The padding bits that fill the last byte and the 16-bit
marker itself are not counted (kept separately as overhead).

Inverse DCT: by default the exact integer "islow" IDCT of libjpeg-turbo, which Pillow uses to decode, so a decode
here equals Pillow's decode bit for bit (checked on all PneumoniaMNIST and BRISC test images, and on corrupted blocks).
- "islow" (default): libjpeg-turbo's islow as built into this Pillow (arm64 NEON), emulated: dequantised values,
  the sums formed before each multiplication and the pass-1 results live in 16-bit lanes (they wrap around on
  overflow), final values are clamped to 0..255. Identical to the C version for every block whose numbers stay in
  range (all error-free blocks); differs only on badly corrupted blocks. Measured against Pillow on 96,469 accepted
  corrupted PneumoniaMNIST blocks: 1 block differs (an all-noise block); see results/codec/summary.md.
- "islow_c": the portable C version (jidctint.c), whose range-limit table wraps outputs modulo 1024 before clamping.
- "float": floating-point IDCT; within 1 grey level of libjpeg.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.fft import idctn

ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
    54, 47, 55, 62, 63])           # zigzag index -> natural (row-major) index


class DecodeError(Exception):
    pass


@dataclass
class EncodedImage:
    height: int
    width: int
    quant: np.ndarray            # (64,) natural order
    dc_table: dict               # (length, code) -> symbol
    ac_table: dict
    block_bits: list             # per block: np.uint8 array of the B_i payload bits
    pad_bits: list               # per block: the padding bits after the payload
    jpeg_bytes: int              # size of the whole file

    @property
    def B(self) -> np.ndarray:
        return np.array([len(b) for b in self.block_bits])


def encode(img: np.ndarray, quality: int = 75) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img, "L").save(buf, format="JPEG", quality=quality, restart_marker_blocks=1)
    return buf.getvalue()


def _huff_table(counts, symbols) -> dict:
    table, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            table[(length, code)] = symbols[k]
            code += 1; k += 1
        code <<= 1
    return table


def parse(data: bytes) -> EncodedImage:
    assert data[:2] == b"\xff\xd8"
    i, quant, tabs, h = 2, {}, {}, None
    restart = None
    while True:
        assert data[i] == 0xFF, "marker expected"
        m = data[i + 1]; L = int.from_bytes(data[i + 2:i + 4], "big"); seg = data[i + 4:i + 2 + L]
        if m == 0xDB:                                   # DQT
            j = 0
            while j < len(seg):
                pq, tq = seg[j] >> 4, seg[j] & 15
                assert pq == 0, "8-bit tables only"
                q = np.zeros(64, int); q[ZIGZAG] = list(seg[j + 1:j + 65]); quant[tq] = q; j += 65
        elif m == 0xC0:                                 # SOF0 (baseline)
            h, w = int.from_bytes(seg[1:3], "big"), int.from_bytes(seg[3:5], "big")
            assert seg[5] == 1, "greyscale only"
            assert seg[7] == 0x11, "no subsampling"
            qid = seg[8]
        elif m in (0xC1, 0xC2, 0xC3):
            raise ValueError("only baseline JPEG is supported")
        elif m == 0xC4:                                 # DHT
            j = 0
            while j < len(seg):
                tc, th = seg[j] >> 4, seg[j] & 15
                counts = list(seg[j + 1:j + 17]); n = sum(counts)
                tabs[(tc, th)] = _huff_table(counts, list(seg[j + 17:j + 17 + n])); j += 17 + n
        elif m == 0xDD:                                 # DRI
            restart = int.from_bytes(seg[:2], "big")
        elif m == 0xDA:                                 # SOS
            td, ta = seg[2] >> 4, seg[2] & 15
            i = i + 2 + L
            break
        i = i + 2 + L
    assert restart == 1, f"restart interval must be one block, got {restart}"
    segments, cur = [], bytearray()
    while True:                                         # split entropy-coded data at RST markers
        b = data[i]
        if b == 0xFF:
            nxt = data[i + 1]
            if nxt == 0x00:
                cur.append(0xFF); i += 2; continue
            if 0xD0 <= nxt <= 0xD7:
                segments.append(bytes(cur)); cur = bytearray(); i += 2; continue
            if nxt == 0xD9:
                segments.append(bytes(cur)); break
            raise ValueError(f"unexpected marker FF{nxt:02X}")
        cur.append(b); i += 1
    nb = (h // 8) * (w // 8)
    assert h % 8 == 0 and w % 8 == 0 and len(segments) == nb, (h, w, len(segments))
    dc, ac = tabs[(0, td)], tabs[(1, ta)]
    payload, pads = [], []
    for sgm in segments:
        bits = np.unpackbits(np.frombuffer(sgm, np.uint8))
        _, used = decode_block_bits(bits, dc, ac)
        pad = bits[used:]
        assert len(pad) < 8 and pad.all(), "padding must be fewer than 8 one-bits"
        payload.append(bits[:used].copy()); pads.append(pad.copy())
    return EncodedImage(h, w, quant[qid], dc, ac, payload, pads, len(data))


def _read_huff(bits, pos, table):
    code = 0
    for length in range(1, 17):
        if pos >= len(bits):
            raise DecodeError("ran out of bits")
        code = (code << 1) | int(bits[pos]); pos += 1
        sym = table.get((length, code))
        if sym is not None:
            return sym, pos
    raise DecodeError("invalid Huffman code")


def _read_value(bits, pos, s):
    if s == 0:
        return 0, pos
    if pos + s > len(bits):
        raise DecodeError("ran out of bits")
    v = 0
    for k in range(s):
        v = (v << 1) | int(bits[pos + k])
    if v < (1 << (s - 1)):                              # JPEG "extend": negative values
        v -= (1 << s) - 1
    return v, pos + s


def decode_block_bits(bits, dc_table, ac_table):
    """Huffman-decode one block. Returns (64 coefficients in zigzag order, bits used)."""
    coef = np.zeros(64, int)
    s, pos = _read_huff(bits, 0, dc_table)
    if s > 11:
        raise DecodeError("DC size out of range")
    coef[0], pos = _read_value(bits, pos, s)
    k = 1
    while k < 64:
        sym, pos = _read_huff(bits, pos, ac_table)
        r, s = sym >> 4, sym & 15
        if s == 0:
            if r == 15:
                k += 16
                if k > 64:
                    raise DecodeError("too many coefficients")
                continue
            break                                        # end of block
        k += r
        if k > 63:
            raise DecodeError("too many coefficients")
        coef[k], pos = _read_value(bits, pos, s)
        k += 1
    return coef, pos


# ---- libjpeg "islow" integer IDCT (jidctint.c, Loeffler-Ligtenberg-Moschytz with 13-bit constants)
CONST_BITS, PASS1_BITS = 13, 2
FIX = {"0_298631336": 2446, "0_390180644": 3196, "0_541196100": 4433, "0_765366865": 6270, "0_899976223": 7373,
       "1_175875602": 9633, "1_501321110": 12299, "1_847759065": 15137, "1_961570560": 16069,
       "2_053119869": 16819, "2_562915447": 20995, "3_072711026": 25172}


def _descale(x, n):
    return (x + (1 << (n - 1))) >> n                     # round half up, arithmetic shift (as DESCALE in libjpeg)


def _wrap16(x):
    """Two's-complement 16-bit wrap-around (what 16-bit SIMD lanes do on overflow)."""
    return ((x + 32768) & 65535) - 32768


def _idct_1d(v, shift, W=lambda x: x):
    """One 8-point pass over the last axis of v (int64), as in jidctint.c; returns the descaled outputs.
    W is applied to the sums formed before each multiplication (identity for the C code, a 16-bit wrap for NEON)."""
    f = FIX
    z2, z3 = v[..., 2], v[..., 6]
    z1 = W(z2 + z3) * f["0_541196100"]
    tmp2 = z1 + z3 * (-f["1_847759065"])
    tmp3 = z1 + z2 * f["0_765366865"]
    tmp0 = W(v[..., 0] + v[..., 4]) << CONST_BITS
    tmp1 = W(v[..., 0] - v[..., 4]) << CONST_BITS
    tmp10, tmp13, tmp11, tmp12 = tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2
    t0, t1, t2, t3 = v[..., 7], v[..., 5], v[..., 3], v[..., 1]
    z1, z2, z3, z4 = W(t0 + t3), W(t1 + t2), W(t0 + t2), W(t1 + t3)
    z5 = W(z3 + z4) * f["1_175875602"]
    t0, t1, t2, t3 = t0 * f["0_298631336"], t1 * f["2_053119869"], t2 * f["3_072711026"], t3 * f["1_501321110"]
    z1, z2 = z1 * (-f["0_899976223"]), z2 * (-f["2_562915447"])
    z3, z4 = z3 * (-f["1_961570560"]) + z5, z4 * (-f["0_390180644"]) + z5
    t0, t1, t2, t3 = t0 + z1 + z3, t1 + z2 + z4, t2 + z2 + z3, t3 + z1 + z4
    out = [tmp10 + t3, tmp11 + t2, tmp12 + t1, tmp13 + t0, tmp13 - t0, tmp12 - t1, tmp11 - t2, tmp10 - t3]
    return np.stack([_descale(o, shift) for o in out], axis=-1)


def idct_islow(dequant: np.ndarray, variant: str = "neon") -> np.ndarray:
    """dequant: (..., 8, 8) integer dequantised coefficients, natural order [row, col]. Returns uint8 pixels as
    libjpeg's jpeg_idct_islow. variant "neon": pass-1 results wrap to 16 bits, outputs clamp (libjpeg-turbo arm64,
    matches this Pillow); variant "c": outputs wrap modulo 1024 before clamping (sample_range_limit table, jidctint.c)."""
    x = np.asarray(dequant, np.int64)
    if variant == "neon":                 # 16-bit lanes: dequantised values, pre-multiply sums and pass-1 outputs wrap
        x = _wrap16(x)
        ws = _wrap16(np.swapaxes(_idct_1d(np.swapaxes(x, -1, -2), CONST_BITS - PASS1_BITS, _wrap16), -1, -2))
        y = _idct_1d(ws, CONST_BITS + PASS1_BITS + 3, _wrap16)
    elif variant == "c":                  # jidctint.c: 32-bit arithmetic, range-limit table wraps modulo 1024
        ws = np.swapaxes(_idct_1d(np.swapaxes(x, -1, -2), CONST_BITS - PASS1_BITS), -1, -2)
        y = _idct_1d(ws, CONST_BITS + PASS1_BITS + 3)
        y = ((y + 512) & 1023) - 512
    else:
        raise ValueError(variant)
    return np.clip(y + 128, 0, 255).astype(np.uint8)


def block_pixels(coef_zz: np.ndarray, quant: np.ndarray, idct: str = "islow") -> np.ndarray:
    nat = np.zeros(64, np.int64)
    nat[ZIGZAG] = coef_zz
    deq = (nat * np.asarray(quant, np.int64)).reshape(8, 8)
    if idct == "islow":
        return idct_islow(deq, "neon")
    if idct == "islow_c":
        return idct_islow(deq, "c")
    if idct == "float":
        f = idctn(deq.astype(np.float64), norm="ortho") + 128
        return np.clip(np.round(f), 0, 255).astype(np.uint8)
    raise ValueError(idct)


def decode_image(enc: EncodedImage, received_bits=None, idct: str = "islow"):
    """Decode all blocks. received_bits: optional list of (possibly corrupted) payloads.

    Returns (image uint8 HxW, ok boolean array of blocks that decoded). A block fails if its
    bits contain an invalid code, give too many coefficients, or run out before the block ends;
    the decoder may read on into the block's padding bits, as a real decoder would.
    Failed blocks are left at 0 and must be concealed by the caller.
    """
    gw = enc.width // 8
    out = np.zeros((enc.height, enc.width), np.uint8)
    ok = np.ones(len(enc.block_bits), bool)
    for b in range(len(enc.block_bits)):
        bits = enc.block_bits[b] if received_bits is None else received_bits[b]
        try:
            coef, _ = decode_block_bits(np.concatenate([bits, enc.pad_bits[b]]), enc.dc_table, enc.ac_table)
        except DecodeError:
            ok[b] = False
            continue
        r, c = divmod(b, gw)
        out[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = block_pixels(coef, enc.quant, idct)
    return out, ok


def rebuild_jpeg(data: bytes, enc: EncodedImage, received_bits) -> bytes:
    """A valid JPEG file carrying the (possibly corrupted) block payloads, for checking against Pillow/libjpeg.
    Header and restart markers are copied from the original file; each block's bits are followed by its original
    padding (one-bits), packed to bytes and byte-stuffed. Payload lengths must be unchanged."""
    i = data.index(b"\xff\xda")
    header = data[:i + 2 + int.from_bytes(data[i + 2:i + 4], "big")]
    out = bytearray(header)
    for b, bits in enumerate(received_bits):
        assert len(bits) == len(enc.block_bits[b])
        by = np.packbits(np.concatenate([bits, enc.pad_bits[b]]).astype(np.uint8)).tobytes()
        out += by.replace(b"\xff", b"\xff\x00")
        if b < len(received_bits) - 1:
            out += bytes([0xFF, 0xD0 + (b % 8)])
    out += b"\xff\xd9"
    return bytes(out)

