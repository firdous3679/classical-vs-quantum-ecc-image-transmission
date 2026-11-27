"""Train one classifier from a YAML config.

Usage (fine-tuning: set init_from and jpeg_quality in the config):
  python -m qmit.train --config configs/pn_sender.yaml            # full run
  python -m qmit.train --config configs/pn_sender.yaml --smoke    # small subset, 1 epoch

Writes:
  outputs/runs/<name>/{best.pt,last.pt}             (git-ignored)
  results/runs/<name>/{config.yaml,history.csv,train_summary.json}
The test set is never touched here; model selection uses validation AUC.
"""
from __future__ import annotations

import argparse
import copy
import csv
import time

import numpy as np
import torch
import torch.nn as nn
import yaml

from .data.datasets import augment, jpeg_roundtrip, load_split_arrays, subset, to_tensor
from .metrics import point_metrics
from .models.nets import build_model
from .utils import OUTPUTS, RESULTS, get_device, run_metadata, save_json, set_seed


@torch.no_grad()
def predict(model, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        if xb.dtype == torch.uint8:            # (N, H, W) uint8 -> (N, 1, H, W) in [0, 1], as to_tensor
            xb = xb.float().unsqueeze(1) / 255.0
        out.append(torch.softmax(model(xb), 1).float().cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg = copy.deepcopy(cfg)
        cfg["name"] += "_smoke"
        cfg["epochs"] = 1
        cfg["smoke_subset"] = {"train": 256, "val": 128}
    name = cfg["name"]
    set_seed(cfg["seed"])
    dev = get_device(a.device)

    data = load_split_arrays(cfg["dataset"], cfg["image_size"], cfg.get("crop"))
    classes = data["classes"]
    xtr, ytr = data["folds"]["train"]
    xva, yva = data["folds"]["val"]
    if a.smoke:
        xtr, ytr = subset(xtr, ytr, cfg["smoke_subset"]["train"], cfg["seed"])
        xva, yva = subset(xva, yva, cfg["smoke_subset"]["val"], cfg["seed"])
    if cfg.get("jpeg_quality"):
        # train and select on JPEG-decoded images, as the receiver will see them
        xtr, xva = jpeg_roundtrip(xtr, cfg["jpeg_quality"]), jpeg_roundtrip(xva, cfg["jpeg_quality"])
    # images stay uint8 on the device (4x less memory); converted per batch exactly as to_tensor does
    Xtr, Ytr = torch.from_numpy(np.ascontiguousarray(xtr)).to(dev), torch.from_numpy(ytr).to(dev)
    Xva = torch.from_numpy(np.ascontiguousarray(xva)).to(dev)

    model = build_model(cfg["arch"], len(classes), cfg["pretrained"])
    if cfg.get("init_from"):
        ck = torch.load(OUTPUTS / "runs" / cfg["init_from"] / "best.pt", map_location="cpu")
        assert ck["config"]["arch"] == cfg["arch"] and ck["config"]["role"] == cfg["role"]
        model.load_state_dict(ck["state_dict"])
        cfg["init_from_epoch"] = ck["epoch"]
    model = model.to(dev)
    if cfg.get("class_weights") == "inverse_frequency":
        counts = np.bincount(ytr, minlength=len(classes)).astype(float)
        w = counts.sum() / (len(classes) * counts)
        cfg["class_weight_values"] = w.tolist()
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
    else:
        crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    steps_per_epoch = int(np.ceil(len(Ytr) / bs))
    total = steps_per_epoch * cfg["epochs"]
    warm = steps_per_epoch * cfg.get("warmup_epochs", 0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(cfg["seed"])
    aug = cfg["augmentation"]

    run_dir, res_dir = OUTPUTS / "runs" / name, RESULTS / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    cfg_saved = {**cfg, "device": str(dev), "n_train": int(len(Ytr)), "n_val": int(len(yva)),
                 "meta": run_metadata()}
    yaml.safe_dump(cfg_saved, open(res_dir / "config.yaml", "w"), sort_keys=False)

    key = "auc" if len(classes) == 2 else "auc_macro"
    best, best_ep, hist = -1.0, -1, []
    t0 = time.time()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Ytr), generator=gen).to(dev)
        tot, nb = 0.0, 0
        for i in range(0, len(Ytr), bs):
            j = perm[i:i + bs]
            xb = augment(Xtr[j].float().unsqueeze(1) / 255.0, gen, aug["max_rotation_deg"], aug["max_shift_frac"], aug["hflip"])
            loss = crit(model(xb), Ytr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        pva = predict(model, Xva)
        vm = point_metrics(yva, pva, classes)
        vloss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(pva).clamp_min(1e-8)),
                                              torch.from_numpy(yva)).item())
        row = {"epoch": ep, "train_loss": tot / nb, "val_loss": vloss, "val_auc": vm[key],
               "val_accuracy": vm["accuracy"], "lr": sched.get_last_lr()[0], "time_s": time.time() - t0}
        hist.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if vm[key] > best:
            best, best_ep = vm[key], ep
            torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": ep}, run_dir / "best.pt")
    torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": cfg["epochs"]}, run_dir / "last.pt")

    with open(res_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    save_json({"best_epoch": best_ep, f"best_val_{key}": best, "train_time_s": time.time() - t0,
               "device": str(dev)}, res_dir / "train_summary.json")
    print(f"done: best val {key}={best:.4f} at epoch {best_ep}")


if __name__ == "__main__":
    main()
