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


def block_pixels(coef_zz: np.ndarray, quant: np.ndarray) -> np.ndarray:
    nat = np.zeros(64)
    nat[ZIGZAG] = coef_zz
    f = idctn((nat * quant).reshape(8, 8), norm="ortho") + 128
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def decode_image(enc: EncodedImage, received_bits=None):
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
        out[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = block_pixels(coef, enc.quant)
    return out, ok
