"""Image preparation shared by the datasets.

Order for BRISC: greyscale -> pad to square (black, centred) -> resize.
Masks: threshold at 128 -> pad -> nearest-neighbour resize.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

MASK_THRESHOLD = 128


def to_grey(im: Image.Image) -> tuple[np.ndarray, bool]:
    """Return a uint8 HxW array and whether the source had real colour.

    If R, G and B are identical (a grey image saved as RGB) we take one channel,
    so no pixel value changes. Otherwise PIL's luminance conversion is used.
    """
    if im.mode == "L":
        return np.asarray(im, dtype=np.uint8), False
    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
        return rgb[..., 0].copy(), False
    return np.asarray(im.convert("L"), dtype=np.uint8), True


def pad_to_square(a: np.ndarray, value: int = 0) -> np.ndarray:
    h, w = a.shape
    s = max(h, w)
    out = np.full((s, s), value, dtype=a.dtype)
    top, left = (s - h) // 2, (s - w) // 2
    out[top:top + h, left:left + w] = a
    return out


def resize_image(a: np.ndarray, size: int) -> np.ndarray:
    if a.shape == (size, size):
        return a.copy()
    return np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def binarise_mask(a: np.ndarray, threshold: int = MASK_THRESHOLD) -> np.ndarray:
    return (a >= threshold).astype(np.uint8)


def resize_mask(m: np.ndarray, size: int) -> np.ndarray:
    if m.shape == (size, size):
        return m.copy()
    return np.asarray(Image.fromarray(m).resize((size, size), Image.NEAREST), dtype=np.uint8)
