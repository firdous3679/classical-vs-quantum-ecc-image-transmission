"""RSNA Pneumonia (adjudicated 2018 release) loader.

Rules (Firdous, 26 Nov 2026):
- Labels come only from the "Calculated" label group of
  pneumonia-challenge-annotations-adjudicated-kaggle_2018.json.
  Task: lung opacity (1) vs no opacity (0 = "Normal" + "No Lung Opacity / Not Normal").
  Images with no Calculated label (316) are dropped.
- Expert region: the Calculated "Lung Opacity" boxes (x, y, width, height in 1024x1024 pixels).
- Split by patient (img_id before "_" in the mappings file), 70/15/15, stratified by
  patient label = 1 if any of the patient's images shows opacity, seed 0.
- Images are DICOM (8-bit, 1024x1024). Resized to the chosen size (bilinear); the box mask
  is drawn directly at the chosen size: a pixel is inside if its centre lies in a box.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from ..utils import DATASETS, OUTPUTS

RSNA_ROOT = DATASETS / "rsna-pneumonia"
IMG_DIR = "mdai_rsna_project_x9N20BZa_images_2018-07-20-153330"
ANN_FILE = "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json"
MAP_FILE = "pneumonia-challenge-dataset-mappings_2018.json"
CLASSES = ["no_opacity", "opacity"]
SPLIT_SEED = 0
FRACTIONS = (0.70, 0.15, 0.15)


def build_index(root: Path = RSNA_ROOT, seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, dict]:
    ann = json.load(open(root / ANN_FILE))
    labels = {l["id"]: (g["name"], l["name"]) for g in ann["labelGroups"] for l in g["labels"]}
    calc_names, boxes = {}, {}
    for a in ann["datasets"][0]["annotations"]:
        g, n = labels[a["labelId"]]
        if g != "Calculated":
            continue
        sop = a["SOPInstanceUID"]
        calc_names.setdefault(sop, set()).add(n)
        if n == "Lung Opacity":
            assert (a["height"], a["width"]) == (1024, 1024), "boxes must be in 1024x1024 coordinates"
            d = a["data"]
            boxes.setdefault(sop, []).append((d["x"], d["y"], d["width"], d["height"]))
    mp = pd.DataFrame(json.load(open(root / MAP_FILE)))
    mp["patient_id"] = mp.img_id.str.split("_").str[0]
    mp["path"] = IMG_DIR + "/" + mp.StudyInstanceUID + "/" + mp.SeriesInstanceUID + "/" + mp.SOPInstanceUID + ".dcm"
    rep = {"raw_images": int(len(mp)), "raw_patients": int(mp.patient_id.nunique()),
           "max_images_per_patient": int(mp.patient_id.value_counts().max())}
    has = mp.SOPInstanceUID.isin(calc_names)
    rep["dropped_no_calculated_label"] = int((~has).sum())
    idx = mp[has].copy()
    names = idx.SOPInstanceUID.map(calc_names)
    rep["calculated_label_combinations"] = {" + ".join(sorted(k)): int(v)
                                            for k, v in names.map(lambda s: tuple(sorted(s))).value_counts().items()}
    assert (names.map(len) == 1).all(), "each image must have exactly one Calculated label"
    idx["calc_label"] = names.map(lambda s: next(iter(s)))
    idx["label"] = (idx.calc_label == "Lung Opacity").astype(int)
    idx["boxes"] = idx.SOPInstanceUID.map(lambda s: boxes.get(s, []))
    idx["n_boxes"] = idx.boxes.map(len)
    assert ((idx.label == 1) == (idx.n_boxes > 0)).all(), "boxes must exist exactly on opacity images"

    # patient-level split, stratified by "any opacity"
    pat = idx.groupby("patient_id").label.max()
    p_tr, p_rest = train_test_split(pat.index.to_numpy(), test_size=FRACTIONS[1] + FRACTIONS[2],
                                    stratify=pat.to_numpy(), random_state=seed)
    rest = pat.loc[p_rest]
    p_va, p_te = train_test_split(rest.index.to_numpy(), test_size=FRACTIONS[2] / (FRACTIONS[1] + FRACTIONS[2]),
                                  stratify=rest.to_numpy(), random_state=seed)
    fold = {**{p: "train" for p in p_tr}, **{p: "val" for p in p_va}, **{p: "test" for p in p_te}}
    idx["fold"] = idx.patient_id.map(fold)
    idx = idx.sort_values(["fold", "path"]).reset_index(drop=True)
    idx = idx[["fold", "path", "SOPInstanceUID", "img_id", "patient_id", "calc_label", "label", "n_boxes", "boxes"]]
    rep.update({
        "images": int(len(idx)), "patients": int(idx.patient_id.nunique()),
        "label_counts": {CLASSES[k]: int(v) for k, v in idx.label.value_counts().sort_index().items()},
        "calc_label_counts": idx.calc_label.value_counts().to_dict(),
        "patients_with_both_labels": int((idx.groupby("patient_id").label.nunique() > 1).sum()),
        "fold_images": idx.fold.value_counts().reindex(["train", "val", "test"]).to_dict(),
        "fold_patients": idx.groupby("fold").patient_id.nunique().reindex(["train", "val", "test"]).to_dict(),
        "fold_opacity_share": idx.groupby("fold").label.mean().reindex(["train", "val", "test"]).to_dict(),
        "fold_label_counts": {f: idx[idx.fold == f].label.value_counts().sort_index().rename(
            lambda k: CLASSES[k]).to_dict() for f in ["train", "val", "test"]},
        "boxes_per_opacity_image": idx[idx.label == 1].n_boxes.value_counts().sort_index().to_dict(),
        "split_seed": seed, "fractions": FRACTIONS,
        "stratification": "patient label = 1 if any image of the patient shows opacity"})
    return idx, rep


def box_mask(boxes, size: int, frame: int = 1024) -> np.ndarray:
    """Union of boxes, drawn at size x size: a pixel is inside if its centre lies in a box."""
    s = size / frame
    c = (np.arange(size) + 0.5)
    m = np.zeros((size, size), bool)
    for x, y, w, h in boxes:
        rows = (c >= y * s) & (c < (y + h) * s)
        cols = (c >= x * s) & (c < (x + w) * s)
        m |= rows[:, None] & cols[None, :]
    return m


def _read(path: str, root: Path):
    import pydicom
    d = pydicom.dcmread(root / path)
    a = d.pixel_array
    assert d.PhotometricInterpretation == "MONOCHROME2" and a.dtype == np.uint8, path
    return a, str(d.get("ViewPosition", "")), a.shape


def load_arrays(idx: pd.DataFrame, sizes=(128, 224), root: Path = RSNA_ROOT, cache: bool = True,
                workers: int = 8) -> dict:
    """Decode every DICOM once and resize to each size in `sizes`. Cached per size under outputs/cache/."""
    key = hashlib.sha256("|".join(idx.path).encode()).hexdigest()[:12]
    paths = {s: OUTPUTS / "cache" / f"rsna_{s}_{key}.npz" for s in sizes}
    if cache and all(p.exists() for p in paths.values()):
        return {s: dict(np.load(p, allow_pickle=False)) for s, p in paths.items()}

    def one(r):
        a, view, shape = _read(r.path, root)
        if shape != (1024, 1024):
            raise ValueError(f"unexpected size {shape}: {r.path}")
        im = Image.fromarray(a, "L")
        out = {s: (np.asarray(im.resize((s, s), Image.BILINEAR), np.uint8), box_mask(r.boxes, s)) for s in sizes}
        return out, view

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, idx.itertuples()))
    views = np.array([r[1] for r in res])
    result = {}
    for s in sizes:
        result[s] = {"images": np.stack([r[0][s][0] for r in res]),
                     "masks": np.stack([r[0][s][1] for r in res]).astype(np.uint8),
                     "view": views}
        if cache:
            paths[s].parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(paths[s], **result[s])
    return result
