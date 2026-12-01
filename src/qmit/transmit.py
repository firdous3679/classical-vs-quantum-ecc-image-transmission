"""Sending one image's blocks over the channel (Phase 2). Rules: brief of 30 Nov 2026, DECISIONS.md.

Plain-English summary
- Each 8x8 block i is a string of B_i bits (per-block JPEG-75, `qmit.jpegblocks`).
- Unprotected block: every bit flips on its own with probability p_u (one physical qubit per bit, X-basis).
- Protected block: the bits are cut into groups of 12 (the last group padded with zeros); each group travels as
  one [[144,12,12]] codeword. Instead of simulating the code again for every image, each group takes the 12-bit
  flip pattern of one codeword drawn at random from the Phase 1 pool for that (gamma, lambda). Bit j of a group
  flips when bit j of the drawn pattern is set. Flips that land on padding bits are dropped.
- Side channel (error-free, classical, counted as overhead): the protection mask (1 bit per block) and the length
  B_i of every block (fixed-width field). The JPEG header is not sent: quality 75, the standard tables and the
  image size are agreed in advance.
- The receiver decodes every block on its own; a block that fails to decode is lost (syntax-only detection) and
  is concealed (edge interpolation by default, neighbour mean as an option).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conceal import conceal
from .crc import WIDTH as CRC_BITS, crc16_bits
from .jpegblocks import EncodedImage, decode_image
from .selection import CODE_K, codewords

DC_MAX_CATEGORY, AC_MAX_CATEGORY = 11, 10          # baseline JPEG, 8-bit samples


def max_block_bits(enc: EncodedImage) -> int:
    """Upper bound on B_i for these Huffman tables: the longest DC code + 11 value bits, plus 63 times the
    longest AC code + 10 value bits, plus one more AC code for a possible end-of-block."""
    dc = max(length for (length, _code), s in enc.dc_table.items()) + DC_MAX_CATEGORY
    ac = max(length + (s & 15) for (length, _code), s in enc.ac_table.items())
    return dc + 64 * ac


def length_field_bits(enc: EncodedImage) -> int:
    """Bits per block-length field on the side channel: enough for any possible B_i (max_block_bits)."""
    return int(np.ceil(np.log2(max_block_bits(enc) + 1)))


def side_channel_bits(enc: EncodedImage) -> dict:
    nb = len(enc.block_bits)
    L = length_field_bits(enc)
    return {"mask_bits": nb, "length_field_bits": L, "length_bits": nb * L, "total": nb + nb * L}


def protected_flip_bits(B: int, pool_flips: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Flip vector (uint8, length B) for one protected block: m = ceil(B/12) codewords drawn uniformly with
    replacement from the pool of 12-bit flip patterns; bit j of codeword g flips block bit 12 g + j."""
    m = int(codewords(np.array([B]))[0])
    pat = pool_flips[rng.integers(0, len(pool_flips), m)].astype(np.uint16)
    bits = ((pat[:, None] >> np.arange(CODE_K, dtype=np.uint16)) & 1).astype(np.uint8).ravel()
    return bits[:B]


@dataclass
class Received:
    image: np.ndarray            # concealed image the receiver sees
    decoded_ok: np.ndarray       # blocks that decoded (not lost)
    corrupted: np.ndarray        # blocks with at least one flipped bit (receiver cannot see this)
    protected: np.ndarray


def transmit(enc: EncodedImage, protect: np.ndarray, p_u: float, pool_flips: np.ndarray,
             rng: np.random.Generator, fill: str = "interp") -> Received:
    """Send every block, decode, conceal lost blocks. protect: boolean per block."""
    rx, corrupted = [], np.zeros(len(enc.block_bits), bool)
    for i, bits in enumerate(enc.block_bits):
        if protect[i]:
            flips = protected_flip_bits(len(bits), pool_flips, rng)
        else:
            flips = (rng.random(len(bits)) < p_u).astype(np.uint8)
        corrupted[i] = bool(flips.any())
        rx.append(bits ^ flips)
    img, ok = decode_image(enc, rx)
    return Received(conceal(img, ok, fill), ok, corrupted, np.asarray(protect, bool).copy())


# ---------------------------------------------------------------- shared random numbers (Phase 4, D41)


@dataclass
class ChannelDraw:
    """One draw of the channel for one image: for every block, the flips its bits would suffer if unprotected
    (enough for payload + checksum) and the pool indices of the codewords it would use if protected
    (enough for payload + checksum). Every scheme uses the same draw, so schemes differ only in what they protect."""
    unprotected_flips: list      # per block: uint8 array, length B_i + 16
    codeword_index: list         # per block: int array, length ceil((B_i + 16) / 12)


def draw_channel(enc: EncodedImage, p_u: float, pool_size: int, rng: np.random.Generator) -> ChannelDraw:
    fl, cw = [], []
    for bits in enc.block_bits:
        n = len(bits) + CRC_BITS
        fl.append((rng.random(n) < p_u).astype(np.uint8))
        cw.append(rng.integers(0, pool_size, -(-n // CODE_K)))
    return ChannelDraw(fl, cw)


def _codeword_flips(n_bits: int, idx: np.ndarray, pool_flips: np.ndarray) -> np.ndarray:
    m = -(-n_bits // CODE_K)
    pat = pool_flips[idx[:m]].astype(np.uint16)
    return ((pat[:, None] >> np.arange(CODE_K, dtype=np.uint16)) & 1).astype(np.uint8).ravel()[:n_bits]


@dataclass
class Delivered:
    image: np.ndarray            # what the classifier sees
    accepted: np.ndarray         # blocks the receiver keeps (not concealed)
    payload_damaged: np.ndarray  # at least one payload bit flipped
    check_damaged: np.ndarray    # at least one checksum bit flipped (checksum pipeline only)

    @property
    def intact(self):
        return self.accepted & ~self.payload_damaged

    @property
    def concealed(self):
        return ~self.accepted

    @property
    def silent(self):
        return self.accepted & self.payload_damaged


def _sent_crc(enc: EncodedImage, i: int) -> np.ndarray:
    """CRC of block i as sent (cached on the encoded image)."""
    if not hasattr(enc, "_crc"):
        enc._crc = [crc16_bits(b) for b in enc.block_bits]
    return enc._crc[i]


def deliver(enc: EncodedImage, protect: np.ndarray, draw: ChannelDraw, pool_flips: np.ndarray,
            checksum: bool = False, fill: str = "interp") -> Delivered:
    """Send one image with a given protection mask and channel draw.
    checksum=False: main pipeline, a block is concealed only if it fails to decode.
    checksum=True : each block carries its 16-bit CRC on the quantum channel (inside its codewords when protected);
                    a block is concealed if it fails to decode or the received CRC does not match the received payload."""
    nb = len(enc.block_bits)
    rx, pdam, cdam, crc_ok = [], np.zeros(nb, bool), np.zeros(nb, bool), np.ones(nb, bool)
    for i, bits in enumerate(enc.block_bits):
        B = len(bits)
        n = B + (CRC_BITS if checksum else 0)
        f = _codeword_flips(n, draw.codeword_index[i], pool_flips) if protect[i] else draw.unprotected_flips[i][:n]
        payload = bits ^ f[:B]
        pdam[i] = bool(f[:B].any())
        if checksum:
            cdam[i] = bool(f[B:].any())
            if pdam[i]:      # payload changed: recompute its CRC and compare with the received CRC bits
                crc_ok[i] = np.array_equal(crc16_bits(payload), _sent_crc(enc, i) ^ f[B:])
            else:            # payload intact: its CRC equals the sent one, so it matches iff no CRC bit flipped
                crc_ok[i] = not cdam[i]
        rx.append(payload)
    img, ok = decode_image(enc, rx)
    accepted = ok & crc_ok
    return Delivered(conceal(img, accepted, fill), accepted, pdam, cdam)

