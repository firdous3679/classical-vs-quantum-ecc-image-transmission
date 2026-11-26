"""PneumoniaMNIST loader and cleaning.

Labels: 0 = normal, 1 = pneumonia. Official train/val/test splits are kept.
Cleaning: every train image whose exact pixels also appear in val is removed
from train (8 distinct images, 10 train rows).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..utils import DATASETS

CLASSES = ["normal", "pneumonia"]
SPLITS = ["train", "val", "test"]
DEFAULT_SIZE = 64


def npz_path(size: int):
    suffix = "" if size == 28 else f"_{size}"
    return DATASETS / "pneumoniamnist" / f"pneumoniamnist{suffix}.npz"


def image_hashes(images: np.ndarray) -> list[str]:
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in images]


@dataclass
class PneumoniaData:
    size: int
    images: dict = field(default_factory=dict)   # split -> (N, H, W) uint8
    labels: dict = field(default_factory=dict)   # split -> (N,) int64
    removed_train_idx: np.ndarray | None = None  # indices into the raw train array
    report: dict = field(default_factory=dict)


def load_pneumonia(size: int = DEFAULT_SIZE, clean: bool = True) -> PneumoniaData:
    d = np.load(npz_path(size))
    raw = {s: (d[f"{s}_images"], d[f"{s}_labels"].reshape(-1).astype(np.int64)) for s in SPLITS}
    out = PneumoniaData(size=size)
    report = {"size": size, "raw_counts": {s: int(len(raw[s][1])) for s in SPLITS}}

    h = {s: image_hashes(raw[s][0]) for s in SPLITS}
    val_set = set(h["val"])
    overlap_idx = np.array([i for i, x in enumerate(h["train"]) if x in val_set], dtype=np.int64)
    report["train_val_overlap_distinct"] = len(set(h["train"]) & val_set)
    report["train_val_overlap_train_rows"] = int(len(overlap_idx))
    report["train_test_overlap_distinct"] = len(set(h["train"]) & set(h["test"]))
    report["val_test_overlap_distinct"] = len(val_set & set(h["test"]))
    report["within_split_extra_copies"] = {s: len(h[s]) - len(set(h[s])) for s in SPLITS}
    # label agreement between the train copy and the val copy of overlapping images
    val_lab = {x: raw["val"][1][i] for i, x in enumerate(h["val"])}
    report["overlap_label_disagreements"] = int(sum(raw["train"][1][i] != val_lab[h["train"][i]]
                                                    for i in overlap_idx))

    for s in SPLITS:
        x, y = raw[s]
        if s == "train" and clean:
            keep = np.setdiff1d(np.arange(len(y)), overlap_idx)
            x, y = x[keep], y[keep]
        out.images[s], out.labels[s] = x, y
    out.removed_train_idx = overlap_idx if clean else np.array([], dtype=np.int64)
    report["clean_counts"] = {s: int(len(out.labels[s])) for s in SPLITS}
    report["class_counts"] = {s: {c: int((out.labels[s] == k).sum()) for k, c in enumerate(CLASSES)}
                              for s in SPLITS}
    out.report = report
    return out
