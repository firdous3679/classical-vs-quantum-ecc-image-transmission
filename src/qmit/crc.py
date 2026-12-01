"""CRC-16/CCITT-FALSE over a bit string (checksum variant, DECISIONS.md D29 and D40).

Polynomial 0x1021, initial value 0xFFFF, bits fed most significant first, no reflection, no final XOR.
Standard check value: the ASCII string "123456789" gives 0x29B1.
"""
from __future__ import annotations

import numpy as np

POLY, INIT, WIDTH = 0x1021, 0xFFFF, 16


def crc16_bits(bits: np.ndarray) -> np.ndarray:
    """CRC of a uint8 bit array (any length); returns the 16 CRC bits, most significant first."""
    reg = INIT
    for b in np.asarray(bits, np.uint8):
        top = ((reg >> 15) & 1) ^ int(b)
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= POLY
    return np.array([(reg >> (15 - k)) & 1 for k in range(WIDTH)], np.uint8)
