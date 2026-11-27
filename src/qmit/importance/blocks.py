"""Importance maps and 8x8 block weights.

Every map M has values in [0, 1] (divided by its own maximum; an all-zero map stays zero).
Block weight w_i = mean of M over 8x8 block i (the handoff's rule). The maximum over
the block is available as the alternative the draft mentions.

Variance baseline (first paper's rule): the pixel variance of each 8x8 block,
spread over that block's pixels, then scaled to [0, 1].
"""
from __future__ import annotations

import numpy as np

BLOCK = 8


def to_blocks(a: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """(N, H, W) -> (N, H/b, W/b, b, b)."""
    n, h, w = a.shape
    assert h % block == 0 and w % block == 0, (h, w)
    return a.reshape(n, h // block, block, w // block, block).transpose(0, 1, 3, 2, 4)


def block_weights(m: np.ndarray, how: str = "mean", block: int = BLOCK) -> np.ndarray:
    """(N, H, W) map -> (N, H/b, W/b) block weights."""
    b = to_blocks(m.astype(np.float64), block)
    if how == "mean":
        return b.mean(axis=(3, 4))
    if how == "max":
        return b.max(axis=(3, 4))
    raise ValueError(how)


def normalise_max(m: np.ndarray) -> np.ndarray:
    """Divide each map by its own maximum, so values lie in [0, 1]."""
    m = np.clip(m.astype(np.float64), 0, None)
    mx = m.reshape(len(m), -1).max(1).reshape(-1, *([1] * (m.ndim - 1)))
    return np.divide(m, mx, out=np.zeros_like(m), where=mx > 0)


def variance_map(images: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Pixel-variance importance map (N, H, W) in [0, 1], constant inside each block."""
    v = to_blocks(images.astype(np.float64), block).var(axis=(3, 4))      # (N, H/b, W/b)
    v = normalise_max(v)
    return np.repeat(np.repeat(v, block, axis=1), block, axis=2)
