"""Evaluate a trained run on the test set (original and JPEG-75 images) with bootstrap CIs.

Usage: python -m qmit.evaluate --run pn_sender_resnet18 [--ckpt best]
Writes results/runs/<run>/test_metrics.json and test_predictions.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .data.datasets import jpeg_roundtrip, load_split_arrays, to_tensor
from .metrics import bootstrap
from .models.nets import build_model
from .train import predict
from .utils import OUTPUTS, RESULTS, get_device, run_metadata, save_json

JPEG_QUALITY = 75


def load_run(run: str, ckpt: str = "best", device=None):
    dev = device or get_device()
    ck = torch.load(OUTPUTS / "runs" / run / f"{ckpt}.pt", map_location="cpu")
    cfg = ck["config"]
    data = load_split_arrays(cfg["dataset"], cfg["image_size"], cfg.get("crop"))
    model = build_model(cfg["arch"], len(data["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(dev).eval(), cfg, data, ck["epoch"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best")
    a = ap.parse_args(argv)
    dev = get_device()
    model, cfg, data, epoch = load_run(a.run, a.ckpt, dev)
    classes = data["classes"]
    xte, yte = data["folds"]["test"]
    out = {"run": a.run, "checkpoint": a.ckpt, "checkpoint_epoch": epoch, "meta": run_metadata(),
           "jpeg_quality": JPEG_QUALITY, "results": {}}
    preds = {"label": yte}
    for variant, x in [("original", xte), (f"jpeg{JPEG_QUALITY}", jpeg_roundtrip(xte, JPEG_QUALITY))]:
        p = predict(model, to_tensor(x).to(dev))
        out["results"][variant] = bootstrap(yte, p, classes)
        for c, name in enumerate(classes):
            preds[f"prob_{name}_{variant}"] = p[:, c]
        preds[f"pred_{variant}"] = p.argmax(1)
    res = RESULTS / "runs" / a.run
    save_json(out, res / "test_metrics.json")
    pd.DataFrame(preds).to_csv(res / "test_predictions.csv", index_label="test_index")
    for v, r in out["results"].items():
        print(v, {k: round(m["value"], 4) for k, m in r["metrics"].items()})


if __name__ == "__main__":
    main()
