"""BRISC 2025 loader and cleaning.

Classification task: 4 classes (glioma, meningioma, no_tumor, pituitary).
File-name tumour codes are gl / me / no / pi ("no" for no tumour; the dataset
README's "nt" is wrong).

Cleaning (classification):
  1. Drop every train image whose sha256 also occurs in test (7 groups).
     The test set is never changed.
  2. Keep one copy of each remaining train-only duplicate group.
  3. Split 15% of the cleaned train set into validation, stratified by class.

Preprocessing: greyscale -> pad to square (black, centred) -> resize (bilinear).
Masks: threshold 128 -> pad -> resize (nearest). Masks are taken from the
segmentation task and matched to classification images by sha256 (same file
name and split preferred).
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from ..utils import DATASETS, OUTPUTS
from .transforms import binarise_mask, pad_to_square, resize_image, resize_mask, to_grey

BRISC_ROOT = DATASETS / "brisc2025" / "brisc2025"
CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
CODE_TO_CLASS = {"gl": "glioma", "me": "meningioma", "no": "no_tumor", "pi": "pituitary"}
DEFAULT_SIZE = 128
VAL_FRACTION = 0.15
SPLIT_SEED = 0


def read_manifest(root: Path = BRISC_ROOT) -> pd.DataFrame:
    m = pd.read_csv(root / "manifest.csv", dtype={"index": str})
    m["path"] = m["relative_path"].str.replace("\\", "/", regex=False)
    m["linked_path"] = m["linked_image"].fillna("").str.replace("\\", "/", regex=False)
    m["is_mask"] = m["is_mask"].astype(bool)
    return m


def _attach_masks(cls: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    seg = m[m.task == "segmentation"]
    masks = seg[seg.is_mask][["path", "linked_path"]].rename(columns={"path": "mask_path"})
    imgs = seg[~seg.is_mask][["path", "filename", "split", "sha256"]].merge(
        masks, left_on="path", right_on="linked_path", how="left")
    by_name = {(r.filename, r.split): r.mask_path for r in imgs.itertuples()}
    by_sha: dict[str, list[tuple[str, str]]] = {}
    for r in imgs.itertuples():
        by_sha.setdefault(r.sha256, []).append((r.split, r.mask_path))
    out, how = [], []
    for r in cls.itertuples():
        if r.tumor_code == "no":
            out.append(""); how.append("none")
        elif (r.filename, r.split) in by_name:
            out.append(by_name[(r.filename, r.split)]); how.append("filename")
        elif r.sha256 in by_sha:
            cands = sorted(by_sha[r.sha256], key=lambda t: t[0] != r.split)
            out.append(cands[0][1]); how.append("sha256")
        else:
            out.append(""); how.append("missing")
    cls = cls.copy()
    cls["mask_path"], cls["mask_match"] = out, how
    return cls


def build_classification_index(root: Path = BRISC_ROOT, val_fraction: float = VAL_FRACTION,
                               seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, dict]:
    m = read_manifest(root)
    cls = m[m.task == "classification"].copy()
    assert set(cls.tumor_code) <= set(CODE_TO_CLASS), set(cls.tumor_code)
    assert (cls.tumor_code.map(CODE_TO_CLASS) == cls.tumor_label).all()
    cls["label"] = cls.tumor_label.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    cls = cls.sort_values("path").reset_index(drop=True)
    rep: dict = {"raw_counts": cls.split.value_counts().to_dict()}

    dup = cls[cls.duplicated("sha256", keep=False)]
    rep["duplicate_groups"] = int(dup.sha256.nunique())
    rep["duplicate_rows"] = int(len(dup))
    test_sha = set(cls[cls.split == "test"].sha256)
    cross = dup.groupby("sha256").split.nunique()
    rep["train_test_duplicate_groups"] = int((cross > 1).sum())

    test = cls[cls.split == "test"].copy()
    train = cls[cls.split == "train"]
    in_test = train.sha256.isin(test_sha)
    rep["train_rows_dropped_in_test"] = int(in_test.sum())
    train = train[~in_test]
    extra = train.duplicated("sha256", keep="first")
    rep["train_rows_dropped_duplicate_copy"] = int(extra.sum())
    train = train[~extra].copy()

    tr, va = train_test_split(train, test_size=val_fraction, stratify=train.label, random_state=seed)
    tr = tr.copy(); va = va.copy()
    tr["fold"], va["fold"], test["fold"] = "train", "val", "test"
    idx = pd.concat([tr, va, test]).sort_values(["fold", "path"]).reset_index(drop=True)
    idx = _attach_masks(idx, m)
    rep["clean_counts"] = idx.fold.value_counts().reindex(["train", "val", "test"]).to_dict()
    rep["class_counts"] = {f: idx[idx.fold == f].tumor_label.value_counts().reindex(CLASSES).to_dict()
                           for f in ["train", "val", "test"]}
    rep["mask_match"] = idx.groupby(["fold", "mask_match"]).size().unstack(fill_value=0).to_dict("index")
    rep["val_fraction"], rep["split_seed"] = val_fraction, seed
    return idx, rep


def build_segmentation_index(root: Path = BRISC_ROOT) -> tuple[pd.DataFrame, dict]:
    """Image/mask pairs of the segmentation task. Train copies of test images are dropped."""
    m = read_manifest(root)
    seg = m[m.task == "segmentation"]
    imgs = seg[~seg.is_mask][["path", "filename", "split", "sha256", "tumor_label"]]
    masks = seg[seg.is_mask][["path", "linked_path"]].rename(columns={"path": "mask_path"})
    pairs = imgs.merge(masks, left_on="path", right_on="linked_path", how="left").drop(columns="linked_path")
    rep = {"raw_counts": pairs.split.value_counts().to_dict(),
           "pairs_missing_mask": int(pairs.mask_path.isna().sum())}
    pairs["name_match"] = [Path(i).stem == Path(k).stem for i, k in zip(pairs.path, pairs.mask_path.fillna(""))]
    rep["mask_name_mismatch"] = int((~pairs.name_match).sum())
    test_sha = set(pairs[pairs.split == "test"].sha256)
    drop = (pairs.split == "train") & pairs.sha256.isin(test_sha)
    rep["train_rows_dropped_in_test"] = int(drop.sum())
    pairs = pairs[~drop].reset_index(drop=True)
    rep["clean_counts"] = pairs.split.value_counts().to_dict()
    return pairs, rep


# ---------------------------------------------------------------- pixel loading

def load_image(path: str, size: int, root: Path = BRISC_ROOT) -> tuple[np.ndarray, dict]:
    with Image.open(root / path) as im:
        mode, (w, h) = im.mode, im.size
        a, colour = to_grey(im)
    info = {"orig_w": w, "orig_h": h, "mode": mode, "has_colour": colour}
    return resize_image(pad_to_square(a), size), info


def load_mask(path: str, size: int, root: Path = BRISC_ROOT) -> np.ndarray:
    with Image.open(root / path) as im:
        a = np.asarray(im.convert("L"), dtype=np.uint8)
    return resize_mask(pad_to_square(binarise_mask(a)), size)


def _cache_key(idx: pd.DataFrame, size: int) -> str:
    h = hashlib.sha256()
    h.update(str(size).encode())
    h.update("|".join(idx.path + ":" + idx.mask_path).encode())
    return h.hexdigest()[:12]


def load_arrays(idx: pd.DataFrame, size: int = DEFAULT_SIZE, root: Path = BRISC_ROOT,
                cache: bool = True, workers: int = 8) -> dict:
    """Decode every image (and mask) in `idx` at `size`. Cached under outputs/cache/."""
    key = _cache_key(idx, size)
    cpath = OUTPUTS / "cache" / f"brisc_{size}_{key}.npz"
    if cache and cpath.exists():
        z = np.load(cpath)
        return {k: z[k] for k in z.files}

    def one(r):
        img, info = load_image(r.path, size, root)
        msk = load_mask(r.mask_path, size, root) if r.mask_path else np.zeros((size, size), np.uint8)
        return img, msk, info

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, idx.itertuples()))
    out = {
        "images": np.stack([r[0] for r in res]),
        "masks": np.stack([r[1] for r in res]),
        "has_mask": np.array([bool(p) for p in idx.mask_path]),
        "orig_w": np.array([r[2]["orig_w"] for r in res]),
        "orig_h": np.array([r[2]["orig_h"] for r in res]),
        "saved_rgb": np.array([r[2]["mode"] != "L" for r in res]),
        "has_colour": np.array([r[2]["has_colour"] for r in res]),
    }
    if cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cpath, **out)
    return out
