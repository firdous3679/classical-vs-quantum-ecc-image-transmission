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


# ------------------------------------------------------------ crop to head (BRISC)
HEAD_BLUR_FRAC = 0.01        # Gaussian blur sigma as a fraction of the longer side
HEAD_MIN_THRESHOLD = 15      # grey level; background of these MRI JPEGs is darker than this
HEAD_REL_THRESHOLD = 0.15    # ... or 15% of the 99th percentile, whichever is larger
HEAD_KEEP_FRAC = 0.05        # keep components with >= 5% of the largest one's area
HEAD_MARGIN_FRAC = 0.04      # margin added on each side, as a fraction of the box side


def head_box(a: np.ndarray) -> tuple[int, int, int]:
    """Square box (centre row, centre col, side) around the head in a grey image.

    The background is removed with a threshold on a lightly blurred copy. The box
    covers every bright region at least 5% as large as the biggest one, so the
    scalp and the brain are kept even if dark bone separates them.
    """
    from scipy import ndimage

    h, w = a.shape
    b = ndimage.gaussian_filter(a.astype(np.float32), HEAD_BLUR_FRAC * max(h, w))
    thr = max(HEAD_MIN_THRESHOLD, HEAD_REL_THRESHOLD * np.percentile(b, 99))
    lab, n = ndimage.label(b > thr)
    if n == 0:
        return h // 2, w // 2, max(h, w)
    areas = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = np.flatnonzero(areas >= HEAD_KEEP_FRAC * areas.max()) + 1
    rows, cols = np.nonzero(np.isin(lab, keep))
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = int(round(max(r1 - r0, c1 - c0) * (1 + 2 * HEAD_MARGIN_FRAC)))
    return (r0 + r1) // 2, (c0 + c1) // 2, side


def crop_square(a: np.ndarray, cy: int, cx: int, side: int, value: int = 0) -> np.ndarray:
    """Square crop centred at (cy, cx); parts outside the image are filled with `value`."""
    out = np.full((side, side), value, dtype=a.dtype)
    top, left = cy - side // 2, cx - side // 2
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + side, a.shape[0]), min(left + side, a.shape[1])
    if r1 > r0 and c1 > c0:
        out[r0 - top:r1 - top, c0 - left:c1 - left] = a[r0:r1, c0:c1]
    return out
