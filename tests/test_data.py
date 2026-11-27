"""Checks that the data layer reproduces the counts verified by hand on 26 Nov 2026."""
import hashlib

import numpy as np
import pytest
from PIL import Image

from qmit.data import brisc, pneumonia
from qmit.data.transforms import binarise_mask, pad_to_square, resize_mask, to_grey


# ------------------------------------------------------------ PneumoniaMNIST

@pytest.fixture(scope="module")
def pn64():
    return pneumonia.load_pneumonia(64)


def test_pneumonia_files_exist():
    for s in (28, 64, 128, 224):
        assert pneumonia.npz_path(s).exists()


def test_pneumonia_raw_counts_and_format():
    d = np.load(pneumonia.npz_path(64))
    assert sorted(d.files) == sorted(["train_images", "train_labels", "val_images",
                                      "val_labels", "test_images", "test_labels"])
    assert d["train_images"].dtype == np.uint8 and d["train_images"].shape[1:] == (64, 64)
    assert d["train_labels"].shape == (4708, 1)
    assert len(d["val_labels"]) == 524 and len(d["test_labels"]) == 624
    assert set(np.unique(d["train_labels"])) == {0, 1}


def test_pneumonia_class_imbalance_raw():
    y = np.load(pneumonia.npz_path(64))["train_labels"].ravel()
    assert (y == 1).sum() == 3494 and (y == 0).sum() == 1214


def test_pneumonia_overlap_removed(pn64):
    r = pn64.report
    assert r["train_val_overlap_distinct"] == 8
    assert r["train_val_overlap_train_rows"] == 10
    assert r["clean_counts"] == {"train": 4698, "val": 524, "test": 624}
    val = set(pneumonia.image_hashes(pn64.images["val"]))
    assert not val & set(pneumonia.image_hashes(pn64.images["train"]))


def test_pneumonia_no_train_test_overlap(pn64):
    assert pn64.report["train_test_overlap_distinct"] == 0
    assert pn64.report["val_test_overlap_distinct"] == 0


@pytest.mark.parametrize("size", [28, 128, 224])
def test_pneumonia_same_rows_removed_at_every_size(pn64, size):
    other = pneumonia.load_pneumonia(size)
    np.testing.assert_array_equal(other.removed_train_idx, pn64.removed_train_idx)


# ------------------------------------------------------------ BRISC

@pytest.fixture(scope="module")
def bidx():
    return brisc.build_classification_index()


def test_brisc_raw_counts():
    m = brisc.read_manifest()
    c = m[m.task == "classification"]
    assert (c.split == "train").sum() == 5000 and (c.split == "test").sum() == 1000
    s = m[(m.task == "segmentation") & (~m.is_mask)]
    assert (s.split == "train").sum() == 3933 and (s.split == "test").sum() == 860
    assert set(c.tumor_code) == {"gl", "me", "no", "pi"}  # "no", not "nt"


def test_brisc_files_on_disk_match_folders():
    root = brisc.BRISC_ROOT / "classification_task"
    for split, n in (("train", 5000), ("test", 1000)):
        files = [p for c in brisc.CLASSES for p in (root / split / c).glob("*.jpg")]
        assert len(files) == n
    for split, n in (("train", 3933), ("test", 860)):
        base = brisc.BRISC_ROOT / "segmentation_task" / split
        imgs = sorted(p.stem for p in (base / "images").glob("*.jpg"))
        masks = sorted(p.stem for p in (base / "masks").glob("*.png"))
        assert len(imgs) == n and imgs == masks


def test_brisc_duplicates_and_cleaning(bidx):
    idx, rep = bidx
    assert rep["duplicate_groups"] == 46
    assert rep["train_test_duplicate_groups"] == 7
    test = idx[idx.fold == "test"]
    trainval = idx[idx.fold != "test"]
    assert len(test) == 1000                       # test unchanged
    assert not set(test.sha256) & set(trainval.sha256)
    assert trainval.sha256.is_unique
    assert len(trainval) == 5000 - rep["train_rows_dropped_in_test"] - rep["train_rows_dropped_duplicate_copy"]


def test_brisc_val_is_stratified(bidx):
    idx, _ = bidx
    tv = idx[idx.fold != "test"]
    frac = tv[tv.fold == "val"].label.value_counts() / tv.label.value_counts()
    assert ((frac - 0.15).abs() < 0.01).all()


def test_brisc_every_tumour_image_has_mask(bidx):
    idx, _ = bidx
    tumour = idx.label != brisc.CLASSES.index("no_tumor")
    assert (idx[tumour].mask_path != "").all()
    assert (idx[~tumour].mask_path == "").all()


@pytest.mark.slow
def test_brisc_sha256_matches_files():
    m = brisc.read_manifest()
    bad = [p for p, h in zip(m.path, m.sha256)
           if hashlib.sha256((brisc.BRISC_ROOT / p).read_bytes()).hexdigest() != h]
    assert bad == []


def test_brisc_arrays(bidx):
    idx, _ = bidx
    a = brisc.load_arrays(idx, 128)
    assert a["images"].shape == (len(idx), 128, 128) and a["images"].dtype == np.uint8
    assert set(np.unique(a["masks"])) <= {0, 1}
    assert a["has_colour"].sum() == 0              # RGB files carry no colour
    assert a["saved_rgb"].sum() > 0
    assert (a["masks"][~a["has_mask"]] == 0).all()
    assert (a["masks"][a["has_mask"]].reshape(a["has_mask"].sum(), -1).sum(1) > 0).all()


@pytest.mark.parametrize("crop", ["head", "none"])
def test_brisc_crop_keeps_every_tumour_pixel(bidx, crop):
    idx, _ = bidx
    a = brisc.load_arrays(idx, 128, crop=crop)
    assert (a["mask_px_lost"] == 0).all()
    assert (a["box_side"] > 0).all()


def test_head_box_on_synthetic_head():
    from qmit.data.transforms import crop_square, head_box
    img = np.zeros((300, 200), np.uint8)
    yy, xx = np.mgrid[:300, :200]
    img[((yy - 150) / 120) ** 2 + ((xx - 100) / 70) ** 2 <= 1] = 120   # ellipse "head"
    cy, cx, side = head_box(img)
    assert abs(cy - 150) <= 2 and abs(cx - 100) <= 2
    assert 240 <= side <= 270          # head height 240 plus a small margin
    c = crop_square(img, cy, cx, side)
    assert c.shape == (side, side) and c.sum() == img.sum()   # nothing of the head is cut


# ------------------------------------------------------------ transforms

def test_pad_keeps_aspect_and_centres():
    a = np.ones((4, 8), np.uint8)
    p = pad_to_square(a)
    assert p.shape == (8, 8) and p[2:6].all() and not p[:2].any() and not p[6:].any()


def test_mask_threshold_and_nearest():
    m = np.array([[0, 127], [128, 255]], np.uint8)
    np.testing.assert_array_equal(binarise_mask(m), [[0, 0], [1, 1]])
    r = resize_mask(binarise_mask(np.full((10, 10), 200, np.uint8)), 4)
    assert set(np.unique(r)) == {1}


def test_grey_from_grey_rgb_is_lossless():
    g = np.random.default_rng(0).integers(0, 256, (5, 5), dtype=np.uint8)
    im = Image.fromarray(np.stack([g] * 3, -1), "RGB")
    out, colour = to_grey(im)
    assert not colour and np.array_equal(out, g)


# ------------------------------------------------------------ BRISC 3-class task

@pytest.fixture(scope="module")
def bidx3():
    return brisc.build_classification_index_3class()


def test_brisc3_same_membership_as_4class(bidx, bidx3):
    idx4, _ = bidx
    idx3, rep = bidx3
    assert set(idx3.tumor_label) == set(brisc.CLASSES_3)
    keep4 = idx4[idx4.tumor_label != "no_tumor"]
    for f in ["train", "val", "test"]:
        assert set(idx3[idx3.fold == f].path) == set(keep4[keep4.fold == f].path)
    assert rep["clean_counts"]["test"] == 860


def test_brisc3_every_test_image_has_mask(bidx3):
    idx3, _ = bidx3
    test = idx3[idx3.fold == "test"]
    assert (test.mask_path != "").all()
    assert test.mask_path.str.startswith("segmentation_task/test/masks/").all()
    assert all((brisc.BRISC_ROOT / p).exists() for p in test.mask_path)


def test_brisc3_test_equals_segmentation_test(bidx3):
    """Same 860 images as segmentation_task/test: same file names and identical bytes (sha256)."""
    idx3, _ = bidx3
    test = idx3[idx3.fold == "test"]
    m = brisc.read_manifest()
    seg = m[(m.task == "segmentation") & (m.split == "test") & (~m.is_mask)]
    assert len(test) == len(seg) == 860
    assert set(test.filename) == set(seg.filename)
    sha_seg = dict(zip(seg.filename, seg.sha256))
    assert all(sha_seg[f] == h for f, h in zip(test.filename, test.sha256))
