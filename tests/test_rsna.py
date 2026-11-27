"""RSNA data layer: counts and split rules confirmed with Firdous on 26 Nov 2026."""
import numpy as np
import pytest

from qmit.data import rsna


@pytest.fixture(scope="module")
def built():
    return rsna.build_index()


def test_counts(built):
    idx, rep = built
    assert rep["raw_images"] == 30000 and rep["raw_patients"] == 12274
    assert rep["max_images_per_patient"] == 75
    assert rep["dropped_no_calculated_label"] == 316
    assert len(idx) == 29684
    assert rep["label_counts"] == {"no_opacity": 22578, "opacity": 7106}
    assert rep["calc_label_counts"] == {"No Lung Opacity / Not Normal": 12788, "Normal": 9790, "Lung Opacity": 7106}


def test_patient_id_is_prefix_of_img_id(built):
    idx, _ = built
    assert (idx.img_id.str.split("_").str[0] == idx.patient_id).all()


def test_no_patient_in_two_folds(built):
    idx, _ = built
    assert (idx.groupby("patient_id").fold.nunique() == 1).all()


def test_split_fractions_by_patient(built):
    idx, _ = built
    pat = idx.groupby("patient_id").agg(fold=("fold", "first"), label=("label", "max"))
    frac = pat.fold.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.01 and abs(frac["val"] - 0.15) < 0.01 and abs(frac["test"] - 0.15) < 0.01
    pos = pat.groupby("fold").label.mean()
    assert (pos - pat.label.mean()).abs().max() < 0.01          # stratified by patient label


def test_boxes_only_on_opacity_and_inside_frame(built):
    idx, _ = built
    assert ((idx.label == 1) == (idx.n_boxes > 0)).all()
    for bxs in idx.boxes[idx.label == 1]:
        for x, y, w, h in bxs:
            assert w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= 1024.5 and y + h <= 1024.5


def test_box_mask_scaling():
    m = rsna.box_mask([(512, 0, 512, 256)], 128)
    assert m.sum() == 64 * 32 and m[:32, 64:].all()


@pytest.mark.parametrize("size", [128, 224])
def test_arrays(built, size):
    idx, _ = built
    a = rsna.load_arrays(idx)[size]
    assert a["images"].shape == (29684, size, size) and a["images"].dtype == np.uint8
    pos = idx.label.to_numpy() == 1
    area = a["masks"].reshape(len(idx), -1).sum(1)
    assert (area[pos] > 0).all() and (area[~pos] == 0).all()
    assert set(np.unique(a["view"])) == {"AP", "PA"}
