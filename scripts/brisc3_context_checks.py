"""Context-reliance checks for the 3-class BRISC models (rules fixed in IMPLEMENTATION_LOG.md, Stage 3d,
before this script was first run).

1. Erase test (both models): fill the tumour region (mask dilated 1 px) with the mean of a 3 px
   ring of head tissue just outside it; control = same shape moved inside the head, away from
   the tumour, filled from its own ring. Re-encode JPEG-75, predict, and count how many
   predictions change relative to the unerased JPEG-75 image.
2. Grad-CAM inside the mask (sender only): (CAM share inside mask) / (mask share of image).
3. Accuracy per class and by original format group (512x512 or not), both models.

Decision rule (per model): context-reliant if share_changed_tumour < 0.5
or share_changed_tumour <= share_changed_control (point estimates).

Usage: python scripts/brisc3_context_checks.py
Writes results/brisc3_context/{context_checks.json,context_checks.md,erase_examples.png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

from qmit.data.datasets import jpeg_roundtrip, to_tensor
from qmit.data.transforms import HEAD_MIN_THRESHOLD, HEAD_REL_THRESHOLD
from qmit.evaluate import load_run
from qmit.importance.gradcam import gradcam_batched
from qmit.train import predict
from qmit.utils import RESULTS, get_device, run_metadata, save_json

RUNS = {"sender": "brisc3_sender_resnet18", "evaluator": "brisc3_evaluator_densenet121"}
OUT = RESULTS / "brisc3_context"
SEED, N_BOOT, BOOT_SEED = 0, 2000, 12345
DILATE_PX, RING_PX, MAX_TRIES = 1, 3, 1000
SQ = np.ones((3, 3), bool)


def head_tissue(img):
    b = ndimage.gaussian_filter(img.astype(np.float32), 1.0)
    return b > max(HEAD_MIN_THRESHOLD, HEAD_REL_THRESHOLD * np.percentile(b, 99))


def ring_of(region, tissue):
    ring = ndimage.binary_dilation(region, SQ, iterations=RING_PX) & ~region
    r = ring & tissue
    return r if r.any() else ring


def fill(img, region, tissue):
    out = img.copy()
    out[region] = int(round(img[ring_of(region, tissue)].mean()))
    return out


def shift(region, dy, dx):
    h, w = region.shape
    r, c = np.nonzero(region)
    r2, c2 = r + dy, c + dx
    if r2.min() < 0 or c2.min() < 0 or r2.max() >= h or c2.max() >= w:
        return None
    out = np.zeros_like(region); out[r2, c2] = True
    return out


def control_region(region, tissue, rng):
    forbidden = ndimage.binary_dilation(region, SQ, iterations=RING_PX)
    h, w = region.shape
    for _ in range(MAX_TRIES):
        s = shift(region, int(rng.integers(-h, h)), int(rng.integers(-w, w)))
        if s is None or not tissue[s].all():
            continue
        if (ndimage.binary_dilation(s, SQ, iterations=RING_PX) & forbidden).any():
            continue
        return s
    return None


def boot_share(x, rng_seed=BOOT_SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(rng_seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"value": float(x.mean()), "ci95_low": float(lo), "ci95_high": float(hi), "n": int(len(x))}


def boot_median(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"value": float(np.median(x)), "ci95_low": float(lo), "ci95_high": float(hi), "n": int(len(x))}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="e.g. _smoke, for a dry run on smoke checkpoints")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    global OUT
    if a.suffix:
        OUT = OUT.parent / (OUT.name + a.suffix)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device(a.device)
    models, data = {}, None
    for role, run in RUNS.items():
        run = run + a.suffix
        m, cfg, d, ep = load_run(run, "best", dev)
        assert cfg["role"] == role
        models[role] = (m, cfg, ep)
        data = d
    idx, arr = data["index"], data["arrays"]
    sel = (idx.fold == "test").to_numpy()
    x_raw = arr["images"][sel]
    masks = arr["masks"][sel].astype(bool)
    y = idx.label.to_numpy()[sel]
    is512 = ((arr["orig_w"] == 512) & (arr["orig_h"] == 512))[sel]
    classes = data["classes"]
    assert masks.reshape(len(masks), -1).any(1).all(), "every test image must have a mask"

    # ---- build erased images (deterministic)
    rng = np.random.default_rng(SEED)
    x_tum, x_ctl, ok_ctl = x_raw.copy(), x_raw.copy(), np.zeros(len(x_raw), bool)
    regions, ctl_regions = [], []
    for i, (img, m) in enumerate(zip(x_raw, masks)):
        tissue = head_tissue(img)
        region = ndimage.binary_dilation(m, SQ, iterations=DILATE_PX)
        x_tum[i] = fill(img, region, tissue)
        c = control_region(region, tissue, rng)
        regions.append(region); ctl_regions.append(c)
        if c is not None:
            x_ctl[i] = fill(img, c, tissue); ok_ctl[i] = True
    ref, tum, ctl = (jpeg_roundtrip(a, 75) for a in (x_raw, x_tum, x_ctl))

    res = {"meta": run_metadata(), "runs": RUNS, "n_test": int(len(y)),
           "settings": {"dilate_px": DILATE_PX, "ring_px": RING_PX, "control_seed": SEED,
                        "control_max_tries": MAX_TRIES, "n_boot": N_BOOT, "boot_seed": BOOT_SEED},
           "control_placed": int(ok_ctl.sum()), "control_not_placed": int((~ok_ctl).sum()),
           "erase": {}, "accuracy": {}}
    preds = {}
    for role, (m, cfg, ep) in models.items():
        p_ref = predict(m, to_tensor(ref).to(dev)).argmax(1)
        p_tum = predict(m, to_tensor(tum).to(dev)).argmax(1)
        p_ctl = predict(m, to_tensor(ctl).to(dev)).argmax(1)
        preds[role] = (p_ref, p_tum, p_ctl)
        ch_t, ch_c = (p_tum != p_ref), (p_ctl != p_ref)
        diff = (ch_t[ok_ctl].astype(float) - ch_c[ok_ctl].astype(float))
        e = {"checkpoint_epoch": ep,
             "share_changed_tumour_erase_all": boot_share(ch_t),
             "share_changed_tumour_erase_on_control_subset": boot_share(ch_t[ok_ctl]),
             "share_changed_control_erase": boot_share(ch_c[ok_ctl]),
             "paired_difference_tumour_minus_control": boot_share(diff),
             "accuracy_after_tumour_erase": boot_share(p_tum == y),
             "accuracy_reference": boot_share(p_ref == y),
             "tumour_erase_changes_by_true_class": {c: boot_share(ch_t[y == k]) for k, c in enumerate(classes)}}
        st = e["share_changed_tumour_erase_on_control_subset"]["value"]
        sc = e["share_changed_control_erase"]["value"]
        e["rule_share_below_half"] = e["share_changed_tumour_erase_all"]["value"] < 0.5
        e["rule_not_above_control"] = st <= sc
        e["context_reliant"] = bool(e["rule_share_below_half"] or e["rule_not_above_control"])
        res["erase"][role] = e

        acc = {"overall": boot_share(p_ref == y)}
        for k, c in enumerate(classes):
            acc[f"class={c}"] = boot_share(p_ref[y == k] == k)
        for gname, g in [("512x512", is512), ("not_512x512", ~is512)]:
            acc[f"format={gname}"] = boot_share(p_ref[g] == y[g]) if g.any() else None
            for k, c in enumerate(classes):
                gg = g & (y == k)
                acc[f"format={gname},class={c}"] = boot_share(p_ref[gg] == k) if gg.any() else None
        res["accuracy"][role] = acc

    # ---- Grad-CAM inside the mask (sender only)
    m, cfg, _ = models["sender"]
    _, up, tgt, _ = gradcam_batched(m, cfg["role"], to_tensor(ref).to(dev), out_size=ref.shape[1])
    up = up.numpy()
    tot = up.reshape(len(up), -1).sum(1)
    inside = (up * masks).reshape(len(up), -1).sum(1)
    area = masks.reshape(len(masks), -1).mean(1)
    valid = tot > 0
    ratio = (inside[valid] / tot[valid]) / area[valid]
    res["gradcam_sender"] = {
        "target": "predicted class", "layer": "layer4 (16x16 grid), bilinear upsample to 128 px",
        "n_valid": int(valid.sum()), "n_zero_cam": int((~valid).sum()),
        "ratio_median": boot_median(ratio), "ratio_mean": boot_share(ratio),
        "share_inside_mask_median": float(np.median(inside[valid] / tot[valid])),
        "mask_area_share_median": float(np.median(area)),
        "share_images_ratio_above_1": boot_share(ratio > 1),
        "ratio_median_by_true_class": {c: boot_median(ratio[y[valid] == k]) for k, c in enumerate(classes)}}
    save_json(res, OUT / "context_checks.json")

    # ---- Markdown
    f = lambda d: "–" if d is None else f"{d['value']:.3f} [{d['ci95_low']:.3f}, {d['ci95_high']:.3f}] (n={d['n']})"
    L = ["# BRISC 3-class context checks\n",
         "Generated by `python scripts/brisc3_context_checks.py`. Test set, JPEG-75 reference images. "
         "Rules fixed in IMPLEMENTATION_LOG.md (Stage 3d) before the first run. Values: estimate [95% bootstrap CI].\n",
         f"Control region placed for {res['control_placed']} of {res['n_test']} images "
         f"(not placed: {res['control_not_placed']}).\n",
         "## 1. Erase test: share of predictions that change\n",
         "| Model | Tumour erase (all) | Tumour erase (control subset) | Control erase | Difference (paired) | Context-reliant? |",
         "|---|---|---|---|---|---|"]
    for role, e in res["erase"].items():
        L.append(f"| {role} | {f(e['share_changed_tumour_erase_all'])} | {f(e['share_changed_tumour_erase_on_control_subset'])} | "
                 f"{f(e['share_changed_control_erase'])} | {f(e['paired_difference_tumour_minus_control'])} | "
                 f"**{'YES' if e['context_reliant'] else 'NO'}** (share<0.5: {e['rule_share_below_half']}; "
                 f"not above control: {e['rule_not_above_control']}) |")
    L.append("\n| Model | Accuracy, reference | Accuracy after tumour erase | " +
             " | ".join(f"Changed, true {c}" for c in classes) + " |\n|---|---|---|" + "---|" * len(classes))
    for role, e in res["erase"].items():
        L.append(f"| {role} | {f(e['accuracy_reference'])} | {f(e['accuracy_after_tumour_erase'])} | " +
                 " | ".join(f(e["tumour_erase_changes_by_true_class"][c]) for c in classes) + " |")
    g = res["gradcam_sender"]
    L += ["\n## 2. Grad-CAM inside the mask (sender only)\n",
          "Ratio = (share of Grad-CAM weight inside the mask) / (mask's share of the image); 1.0 = no better than random.\n",
          f"- Median ratio: {f(g['ratio_median'])}",
          f"- Mean ratio: {f(g['ratio_mean'])}",
          f"- Share of images with ratio > 1: {f(g['share_images_ratio_above_1'])}",
          f"- Median share of Grad-CAM inside the mask: {g['share_inside_mask_median']:.3f}; "
          f"median mask share of the image: {g['mask_area_share_median']:.4f}",
          f"- Images with an all-zero Grad-CAM (excluded): {g['n_zero_cam']}",
          "- Median ratio by true class: " + "; ".join(f"{c} {f(v)}" for c, v in g["ratio_median_by_true_class"].items()),
          "\n## 3. Accuracy per class and by original format (JPEG-75 test images)\n",
          "| Group | Sender | Evaluator |\n|---|---|---|"]
    for key in res["accuracy"]["sender"]:
        L.append(f"| {key} | {f(res['accuracy']['sender'][key])} | {f(res['accuracy']['evaluator'][key])} |")
    (OUT / "context_checks.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- example figure: reference, tumour erased, control erased, sender Grad-CAM
    ex = np.random.default_rng(SEED).choice(np.flatnonzero(ok_ctl), 6, replace=False)
    fig, ax = plt.subplots(6, 4, figsize=(9, 13.5))
    for r, i in enumerate(ex):
        pr, pt, pc = (preds["sender"][j][i] for j in range(3))
        for c, (im, title) in enumerate([(ref[i], f"reference: {classes[pr]}"),
                                         (tum[i], f"tumour erased: {classes[pt]}"),
                                         (ctl[i], f"control erased: {classes[pc]}")]):
            ax[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
            ax[r, c].contour(regions[i] if c != 2 else ctl_regions[i], levels=[0.5], colors="r", linewidths=0.6)
            ax[r, c].set_title(title, fontsize=7); ax[r, c].axis("off")
        ax[r, 3].imshow(ref[i], cmap="gray", vmin=0, vmax=255)
        ax[r, 3].imshow(up[i], cmap="jet", alpha=0.4); ax[r, 3].contour(masks[i], levels=[0.5], colors="w", linewidths=0.6)
        ax[r, 3].set_title(f"sender Grad-CAM (true {classes[y[i]]})", fontsize=7); ax[r, 3].axis("off")
    fig.suptitle("BRISC test examples (sender predictions). Red outline: erased region. White: expert mask.", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "erase_examples.png", dpi=110)


if __name__ == "__main__":
    main()
