"""Uniform access to both datasets as uint8 arrays + labels, and GPU augmentation."""
from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import brisc, pneumonia, rsna


def load_split_arrays(dataset: str, size: int, crop: str | None = None) -> dict:
    """Return {fold: (images uint8 (N,H,W), labels int64 (N,))} plus class names."""
    if dataset == "pneumoniamnist":
        d = pneumonia.load_pneumonia(size)
        folds = {s: (d.images[s], d.labels[s]) for s in pneumonia.SPLITS}
        return {"folds": folds, "classes": pneumonia.CLASSES, "report": d.report}
    if dataset in ("brisc", "brisc3"):
        if dataset == "brisc":
            idx, rep = brisc.build_classification_index()
            classes = brisc.CLASSES
        else:
            idx, rep = brisc.build_classification_index_3class()
            classes = brisc.CLASSES_3
        arr = brisc.load_arrays(idx, size, crop or brisc.DEFAULT_CROP)
        folds = {}
        for f in ["train", "val", "test"]:
            sel = (idx.fold == f).to_numpy()
            folds[f] = (arr["images"][sel], idx.label.to_numpy()[sel].astype(np.int64))
        return {"folds": folds, "classes": classes, "report": rep, "index": idx, "arrays": arr}
    if dataset == "rsna":
        idx, rep = rsna.build_index()
        arr = rsna.load_arrays(idx, (size,))[size]
        folds = {}
        for f in ["train", "val", "test"]:
            sel = (idx.fold == f).to_numpy()
            folds[f] = (arr["images"][sel], idx.label.to_numpy()[sel].astype(np.int64))
        return {"folds": folds, "classes": rsna.CLASSES, "report": rep, "index": idx, "arrays": arr}
    raise ValueError(dataset)


def jpeg_roundtrip(images: np.ndarray, quality: int = 75) -> np.ndarray:
    """Encode and decode each greyscale image with baseline JPEG at `quality`."""
    out = np.empty_like(images)
    for i, a in enumerate(images):
        buf = io.BytesIO()
        Image.fromarray(a, "L").save(buf, format="JPEG", quality=quality)
        out[i] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
    return out


def subset(images, labels, n, seed):
    """Stratified-ish small subset for smoke tests."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[: max(1, n // len(np.unique(labels)))]
                          for c in np.unique(labels)])
    return images[idx], labels[idx]


def to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images).float().unsqueeze(1) / 255.0


def augment(x: torch.Tensor, gen: torch.Generator, max_rot_deg: float, max_shift: float,
            hflip: bool) -> torch.Tensor:
    """Random small rotation + shift (+ optional left-right flip), per image, on device."""
    n = x.shape[0]
    dev = x.device
    ang = (torch.rand(n, generator=gen) * 2 - 1) * math.radians(max_rot_deg)
    tx = (torch.rand(n, generator=gen) * 2 - 1) * max_shift * 2  # grid coords span 2
    ty = (torch.rand(n, generator=gen) * 2 - 1) * max_shift * 2
    flip = (torch.rand(n, generator=gen) < 0.5) if hflip else torch.zeros(n, dtype=torch.bool)
    sx = torch.where(flip, -1.0, 1.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos * sx, -sin, tx], 1),
                         torch.stack([sin * sx, cos, ty], 1)], 1).to(dev)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
