"""Phase 3: clean test results of both classifiers and the importance maps (PneumoniaMNIST, 64x64).

- Test images go through the Phase 2 per-block JPEG-75 codec with no noise (our decoder; equal to Pillow's).
- Sender (ResNet-18, seed 0) and evaluator (DenseNet-121, seed 1): accuracy, AUC, sensitivity, specificity,
  95% bootstrap CIs (2000 resamples, seed 12345). Runs reused from Stage 2 (DECISIONS.md D11).
- Importance sources: Grad-CAM (sender only, predicted class, layer4), pixel variance (variance baseline rule), random
  (uniform weights, seed 1). Block weight w_i = mean of the map over block i; the max is stored as an option.
  The evaluator is never used to build a map.
- Checks against the earlier files: evaluator / sender predictions (Stage 2) and block weights (Stage 4).

Usage: python scripts/phase3_classifiers_importance.py
Writes results/phase3/summary.{md,json}, outputs/importance/pneumoniamnist_phase3.npz, figures/phase3_importance.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qmit import jpegblocks as jb
from qmit.data.datasets import jpeg_roundtrip, to_tensor
from qmit.evaluate import load_run
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.metrics import boot_mean, bootstrap
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, ROOT, get_device, run_metadata, save_json

RUNS = {"sender": "pn_sender_resnet18_jpeg75", "evaluator": "pn_evaluator_densenet121_jpeg75"}
RANDOM_SEED, FIG_SEED, TOPK = 1, 0, [0.10, 0.20, 0.30]
OUT = RESULTS / "phase3"


def fmt(d, nd=3):
    return f"{d['value']:.{nd}f} [{d['ci95_low']:.{nd}f}, {d['ci95_high']:.{nd}f}]"


def top_set(w, frac):
    k = int(round(frac * w.size))
    return set(np.argsort(-w.ravel(), kind="stable")[:k].tolist())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    models = {}
    for role, run in RUNS.items():
        m, cfg, data, ep = load_run(run, "best", dev)
        assert cfg["role"] == role and cfg["dataset"] == "pneumoniamnist" and cfg["image_size"] == 64
        models[role] = (m, cfg, ep)
    classes = data["classes"]
    x_raw, y = data["folds"]["test"]
    x = np.stack([jb.decode_image(jb.parse(jb.encode(im)))[0] for im in x_raw])     # Phase 2 codec, no noise
    same_as_pillow = bool(np.array_equal(x, jpeg_roundtrip(x_raw, 75)))
    res = {"meta": run_metadata(), "n_test": int(len(y)), "classes": classes,
           "test_counts": {c: int((y == k).sum()) for k, c in enumerate(classes)},
           "decoded_equal_to_pillow": same_as_pillow, "models": {}}

    # ---- 1. clean test results
    probs = {}
    for role, (m, cfg, ep) in models.items():
        p = predict(m, to_tensor(x).to(dev))
        probs[role] = p
        b = bootstrap(y, p, classes)
        old = pd.read_csv(RESULTS / "runs" / RUNS[role] / "test_predictions.csv")
        res["models"][role] = {"run": RUNS[role], "arch": cfg["arch"], "seed": cfg["seed"], "best_epoch": ep,
                               "metrics": b["metrics"],
                               "labels_differ_from_stage2_file": int((p.argmax(1) != old.pred_jpeg75.to_numpy()).sum()),
                               "max_abs_prob_diff_from_stage2_file": float(np.abs(p[:, 1] - old[f"prob_{classes[1]}_jpeg75"].to_numpy()).max())}

    # ---- 2. importance maps (sender only) and block weights
    sender = models["sender"][0]
    _, cam_up, cam_pred, _ = gradcam_batched(sender, "sender", to_tensor(x).to(dev), out_size=64)
    cam = normalise_max(cam_up.numpy())
    var = variance_map(x)
    W = {"gradcam_mean": block_weights(cam, "mean"), "gradcam_max": block_weights(cam, "max"),
         "variance_mean": block_weights(var, "mean"), "variance_max": block_weights(var, "max"),
         "random": np.random.default_rng(RANDOM_SEED).random((len(y), 8, 8))}
    np.savez_compressed(OUTPUTS / "importance" / "pneumoniamnist_phase3.npz", labels=y, sender_pred=cam_pred.numpy(),
                        **{f"w_{k}": v for k, v in W.items()})
    s4 = np.load(OUTPUTS / "importance" / "pneumoniamnist_test.npz")
    res["importance"] = {
        "gradcam_target": "sender's predicted class", "gradcam_layer": "layer4 (8x8 grid = one cell per block)",
        "max_abs_diff_vs_stage4": {"gradcam": float(np.abs(W["gradcam_mean"] - s4["w_gradcam"]).max()),
                                   "variance": float(np.abs(W["variance_mean"] - s4["w_variance"]).max())},
        "variance_mean_equals_max": bool(np.allclose(W["variance_mean"], W["variance_max"]))}
    rho = np.nan_to_num([spearmanr(W["variance_mean"][i].ravel(), W["gradcam_mean"][i].ravel()).statistic
                         for i in range(len(y))])
    res["importance"]["spearman_variance_vs_gradcam"] = {
        "all": boot_mean(rho), **{c: boot_mean(rho[y == k]) for k, c in enumerate(classes)}}
    res["importance"]["top_set_overlap"] = {}
    for f in TOPK:
        jac = {}
        for a_, b_ in [("variance_mean", "gradcam_mean"), ("random", "gradcam_mean"), ("gradcam_max", "gradcam_mean")]:
            jac[f"{a_}|{b_}"] = boot_mean([len(top_set(W[a_][i], f) & top_set(W[b_][i], f)) /
                                           len(top_set(W[a_][i], f) | top_set(W[b_][i], f)) for i in range(len(y))])
        res["importance"]["top_set_overlap"][f"{int(f * 100)}%"] = jac
    save_json(res, OUT / "summary.json")

    # ---- report
    L = ["# Phase 3: classifiers and importance maps (PneumoniaMNIST, 64x64)\n",
         "Generated by `python scripts/phase3_classifiers_importance.py`. Test images: the official 624 "
         f"({res['test_counts']}), sent through the Phase 2 per-block JPEG-75 codec with no noise "
         f"(identical to Pillow's decode: {same_as_pillow}). Values: estimate [95% bootstrap CI over test images]. "
         "Sensitivity = pneumonia, specificity = normal, cut-off = the larger probability.\n",
         "## Clean test results (JPEG-75 decoded images)\n",
         "| Role | Model | Seed | Best epoch | Accuracy | AUC | Sensitivity | Specificity |", "|---|---|---|---|---|---|---|---|"]
    for role, e in res["models"].items():
        mt = e["metrics"]
        L.append(f"| {role} | {e['arch']} | {e['seed']} | {e['best_epoch']} | {fmt(mt['accuracy'])} | {fmt(mt['auc'])} | "
                 f"{fmt(mt['sensitivity'])} | {fmt(mt['specificity'])} |")
    L.append("\nCheck against the Stage 2 prediction files: " + "; ".join(
        f"{r}: {e['labels_differ_from_stage2_file']} labels differ, largest probability difference "
        f"{e['max_abs_prob_diff_from_stage2_file']:.1e}" for r, e in res["models"].items()) + ".\n")
    imp = res["importance"]
    L += ["## Importance maps\n",
          "- Sources: **Grad-CAM** of the sender (predicted class, layer4, one cell per 8x8 block, scaled to [0, 1]); "
          "**variance** = pixel variance of each block, scaled to [0, 1] (variance baseline rule); **random** = uniform "
          "weights, seed 1. Block weight w_i = mean of the map over the block (max kept as an option; for variance the "
          f"two are identical: {imp['variance_mean_equals_max']}). The evaluator never builds a map.",
          f"- Same block weights as Stage 4: largest difference Grad-CAM {imp['max_abs_diff_vs_stage4']['gradcam']:.1e}, "
          f"variance {imp['max_abs_diff_vs_stage4']['variance']:.1e}.",
          "- Do variance and Grad-CAM rank the blocks alike? Spearman rank correlation per image, mean over images: "
          f"all {fmt(imp['spearman_variance_vs_gradcam']['all'])}; " + "; ".join(
              f"{c} {fmt(imp['spearman_variance_vs_gradcam'][c])}" for c in classes) + ".\n",
          "Overlap of the top blocks (Jaccard index: shared blocks / blocks in either set; mean over images):\n",
          "| Top share of blocks | Variance vs Grad-CAM | Random vs Grad-CAM | Grad-CAM max vs Grad-CAM mean |",
          "|---|---|---|---|"]
    for f, j in imp["top_set_overlap"].items():
        L.append(f"| {f} | {fmt(j['variance_mean|gradcam_mean'])} | {fmt(j['random|gradcam_mean'])} | "
                 f"{fmt(j['gradcam_max|gradcam_mean'])} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- figure: variance beside saliency
    rng = np.random.default_rng(FIG_SEED)
    ids = np.concatenate([rng.choice(np.flatnonzero(y == c), 3, replace=False) for c in (0, 1)])
    fig, ax = plt.subplots(len(ids), 4, figsize=(8.4, 2.25 * len(ids) + 0.6), layout="constrained")
    for r, i in enumerate(ids):
        pe = probs["sender"][i].argmax()
        ax[r, 0].imshow(x[i], cmap="gray", vmin=0, vmax=255)
        ax[r, 0].set_title(f"test {i}: {classes[y[i]]} (sender says {classes[pe]})", fontsize=8)
        for c_, (k, t) in enumerate([("variance_mean", "variance: block weights"),
                                     ("gradcam_mean", "Grad-CAM: block weights")], start=1):
            im = ax[r, c_].imshow(W[k][i], cmap="viridis", vmin=0, vmax=1)
            ax[r, c_].set_title(t, fontsize=8)
        ax[r, 3].imshow(x[i], cmap="gray", vmin=0, vmax=255)
        ax[r, 3].imshow(cam[i], cmap="jet", alpha=0.4, vmin=0, vmax=1)
        ax[r, 3].set_title("Grad-CAM over the image", fontsize=8)
    for aa in ax.ravel():
        aa.set_xticks([]); aa.set_yticks([])
    fig.colorbar(im, ax=ax[-1, 1:3], orientation="horizontal", shrink=0.9, label="block weight (0–1)")
    fig.suptitle("PneumoniaMNIST test images: pixel-variance weights (old rule) beside sender Grad-CAM weights",
                 fontsize=9)
    fig.savefig(ROOT / "figures" / "phase3_importance.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
