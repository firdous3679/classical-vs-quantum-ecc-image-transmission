"""Experiment A (moving-region work package): train a BRISC tumour-segmentation model from a YAML config.

Training images: the 3,312 BRISC 3-class training images. Epoch selection: validation images minus the 30 pilot
images (D52). The test fold is dropped as soon as the arrays are loaded and never used.

Usage:
  python scripts/segA_train.py --config configs/segA_sender_unet.yaml [--smoke]
  python scripts/segA_train.py --config configs/segA_evaluator_fpn_effb0.yaml [--smoke]
Writes outputs/runs/<name>/{best.pt,last.pt}, results/runs/<name>/{config.yaml,history.csv,train_summary.json}
"""
from __future__ import annotations

import argparse
import copy
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from qmit.data.datasets import augment, jpeg_roundtrip, load_split_arrays
from qmit.models.segnets import build_segmenter
from qmit.utils import OUTPUTS, RESULTS, get_device, run_metadata, save_json, set_seed

PICK_SEED, N_PILOT_PER_CLASS = 0, 10


def load_seg_data(size: int = 128, crop: str = "head"):
    """Train and validation images, masks and labels of the BRISC 3-class split; the test fold is discarded here.
    Returns dict with train / val arrays and the pilot indices (into val)."""
    d = load_split_arrays("brisc3", size, crop)
    idx, arr = d["index"], d["arrays"]
    out = {}
    for f in ("train", "val"):
        sel = (idx.fold == f).to_numpy()
        out[f] = {"x": arr["images"][sel], "m": arr["masks"][sel].astype(np.uint8), "y": idx.label.to_numpy()[sel],
                  "path": idx.path.to_numpy()[sel]}
    del d, arr
    yv = out["val"]["y"]
    rng = np.random.default_rng(PICK_SEED)          # same draw as the BRISC check (scripts/full_run.py)
    out["pilot"] = np.sort(np.concatenate([rng.choice(np.flatnonzero(yv == c), N_PILOT_PER_CLASS, replace=False)
                                           for c in range(3)]))
    out["select"] = np.setdiff1d(np.arange(len(yv)), out["pilot"])
    out["classes"] = ["glioma", "meningioma", "pituitary"]
    return out


def dice_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image Dice of boolean masks (N, H, W); two empty masks give 1."""
    a, b = a.reshape(len(a), -1).astype(bool), b.reshape(len(b), -1).astype(bool)
    inter, tot = (a & b).sum(1), a.sum(1) + b.sum(1)
    return np.where(tot == 0, 1.0, 2 * inter / np.maximum(tot, 1))


@torch.no_grad()
def predict_prob(model, x_uint8: np.ndarray | torch.Tensor, dev, batch: int = 128) -> np.ndarray:
    """Sigmoid probability maps (N, H, W) float32 for uint8 images (N, H, W)."""
    model.eval()
    x = x_uint8 if torch.is_tensor(x_uint8) else torch.from_numpy(np.ascontiguousarray(x_uint8))
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(dev).float().unsqueeze(1) / 255.0
        out.append(torch.sigmoid(model(xb))[:, 0].float().cpu())
    return torch.cat(out).numpy()


def load_segmenter(name: str, dev):
    ck = torch.load(OUTPUTS / "runs" / name / "best.pt", map_location="cpu")
    m = build_segmenter(ck["config"]["arch"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), ck["config"], ck["epoch"]


def bce_dice(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + (1 - dice).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg = copy.deepcopy(cfg); cfg["name"] += "_smoke"; cfg["epochs"] = 1
    set_seed(cfg["seed"])
    dev = get_device()
    D = load_seg_data(cfg["image_size"], cfg["crop"])
    xtr, mtr = D["train"]["x"], D["train"]["m"]
    xse, mse = D["val"]["x"][D["select"]], D["val"]["m"][D["select"]]
    if a.smoke:
        r = np.random.default_rng(cfg["seed"])
        t, s = r.choice(len(xtr), 256, replace=False), r.choice(len(xse), 64, replace=False)
        xtr, mtr, xse, mse = xtr[t], mtr[t], xse[s], mse[s]
    q = cfg["jpeg_quality"]
    xtr, xse = jpeg_roundtrip(xtr, q), jpeg_roundtrip(xse, q)
    Xtr = torch.from_numpy(np.ascontiguousarray(xtr)).to(dev)
    Mtr = torch.from_numpy(np.ascontiguousarray(mtr)).to(dev)

    model = build_segmenter(cfg["arch"], cfg["pretrained"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    spe = int(np.ceil(len(Xtr) / bs)); total = spe * cfg["epochs"]; warm = spe * cfg.get("warmup_epochs", 0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(cfg["seed"])
    aug = cfg["augmentation"]
    run_dir, res_dir = OUTPUTS / "runs" / cfg["name"], RESULTS / "runs" / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({**cfg, "device": str(dev), "n_train": int(len(Xtr)), "n_select": int(len(xse)),
                    "pilot_val_indices": D["pilot"].tolist(), "meta": run_metadata()},
                   open(res_dir / "config.yaml", "w"), sort_keys=False)
    best, best_ep, hist, t0 = -1.0, -1, [], time.time()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(dev)
        tot, nb = 0.0, 0
        for i in range(0, len(Xtr), bs):
            j = perm[i:i + bs]
            both = torch.stack([Xtr[j].float() / 255.0, Mtr[j].float()], 1)       # same geometry for image and mask
            both = augment(both, gen, aug["max_rotation_deg"], aug["max_shift_frac"], aug["hflip"])
            xb, mb = both[:, :1], (both[:, 1:] > 0.5).float()
            loss = bce_dice(model(xb), mb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        d = dice_np(predict_prob(model, xse, dev) > 0.5, mse)
        row = {"epoch": ep, "train_loss": tot / nb, "select_dice": float(d.mean()),
               "select_dice_median": float(np.median(d)), "lr": sched.get_last_lr()[0], "time_s": time.time() - t0}
        hist.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if row["select_dice"] > best:
            best, best_ep = row["select_dice"], ep
            torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": ep}, run_dir / "best.pt")
    torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": cfg["epochs"]}, run_dir / "last.pt")
    with open(res_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    save_json({"best_epoch": best_ep, "best_select_dice": best, "train_time_s": time.time() - t0, "device": str(dev)},
              res_dir / "train_summary.json")
    print(f"done: best selection Dice {best:.4f} at epoch {best_ep}")


if __name__ == "__main__":
    main()
