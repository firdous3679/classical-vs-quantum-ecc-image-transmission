"""RSNA context checks, flat-image floor and capture tests. Rules: IMPLEMENTATION_LOG.md, Stage 6b
(fixed before training). Every result is given for all images, AP only and PA only.

1. Erase test (both models, opacity test images): fill the box region (union of boxes, dilated 1 px)
   with the mean of a 3 px ring of body tissue outside it; control = same shape elsewhere in the body,
   away from the boxes. Re-encode JPEG-75, count changed predictions.
   Rule: context-reliant if share_box < 0.5 or share_box <= share_control.
2. Grad-CAM (sender only): (share inside boxes) / (box share of the image), opacity test images.
3. Flat-image floor: evaluator on flat grey images, and the implied agreement / AUC floor.
4. Capture: top 10/20/30% of blocks and qubit budget rho = 0.1/0.2/0.3 (c_i = B_i),
   for variance, Grad-CAM, expert boxes and random; opacity test images.

Usage: python scripts/rsna_context_capture.py --size 128 [--suffix _smoke --device cpu]
Writes results/rsna/context_capture_<size>.{md,json}, results/rsna/erase_examples_<size>.png,
outputs/importance/rsna_<size>_test.npz
"""
import argparse
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from qmit import jpegblocks as jb
from qmit.data.datasets import jpeg_roundtrip, to_tensor
from qmit.evaluate import load_run
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.selection import select_budget
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, ROOT, get_device, run_metadata, save_json


def _load(name):
    sp = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


cc = _load("brisc3_context_checks")       # head_tissue (body threshold), fill, control_region, boot_share, boot_median
s4 = _load("stage4_importance")            # top_k_masks
SQ = np.ones((3, 3), bool)
FLAT_LEVELS = [0, 32, 64, 96, 128, 160, 192, 224, 255]
BUDGETS, RHOS = [0.10, 0.20, 0.30], [0.1, 0.2, 0.3]
SEED, TIE_SEED, RANDOM_SEED = 0, 0, 1


def f(d):
    return "–" if d is None else f"{d['value']:.3f} [{d['ci95_low']:.3f}, {d['ci95_high']:.3f}] (n={d['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    S = a.size
    OUT = RESULTS / ("rsna" + a.suffix)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device(a.device)
    runs = {"sender": f"rsna_sender_resnet18_{S}{a.suffix}", "evaluator": f"rsna_evaluator_densenet121_{S}{a.suffix}"}
    models = {}
    for role, run in runs.items():
        m, cfg, data, ep = load_run(run, "best", dev)
        assert cfg["role"] == role and cfg["image_size"] == S
        models[role] = (m, cfg, ep)
    idx, arr = data["index"], data["arrays"]
    te = (idx.fold == "test").to_numpy()
    x_raw, masks = arr["images"][te], arr["masks"][te].astype(bool)
    y, view = idx.label.to_numpy()[te], arr["view"][te]
    pos = y == 1
    subsets = {"all": np.ones(len(y), bool), "AP": view == "AP", "PA": view == "PA"}
    ref = jpeg_roundtrip(x_raw, 75)
    res = {"meta": run_metadata(), "size": S, "runs": runs, "n_test": int(len(y)), "n_opacity_test": int(pos.sum())}

    # ---------------- 1. erase test on opacity images
    P = np.flatnonzero(pos)
    rng = np.random.default_rng(SEED)
    x_box, x_ctl, ok = x_raw[P].copy(), x_raw[P].copy(), np.zeros(len(P), bool)
    regions, ctl_regions = [], []
    for k, i in enumerate(P):
        tissue = cc.head_tissue(x_raw[i])
        region = ndimage.binary_dilation(masks[i], SQ, iterations=1)
        x_box[k] = cc.fill(x_raw[i], region, tissue)
        c = cc.control_region(region, tissue, rng)
        regions.append(region); ctl_regions.append(c)
        if c is not None:
            x_ctl[k] = cc.fill(x_raw[i], c, tissue); ok[k] = True
    rb, rc = jpeg_roundtrip(x_box, 75), jpeg_roundtrip(x_ctl, 75)
    res["control_placed"], res["control_not_placed"] = int(ok.sum()), int((~ok).sum())
    res["erase"] = {}
    preds = {}
    for role, (m, cfg, ep) in models.items():
        p_ref_all = predict(m, to_tensor(ref).to(dev))
        p_ref = p_ref_all[P].argmax(1)
        p_box = predict(m, to_tensor(rb).to(dev)).argmax(1)
        p_ctl = predict(m, to_tensor(rc).to(dev)).argmax(1)
        preds[role] = (p_ref_all, p_ref, p_box, p_ctl)
        ch_b, ch_c = p_box != p_ref, p_ctl != p_ref
        e = {"checkpoint_epoch": ep}
        for sub, msk in subsets.items():
            sm = msk[P]
            e[sub] = {"share_changed_box_erase": cc.boot_share(ch_b[sm]),
                      "share_changed_box_erase_control_subset": cc.boot_share(ch_b[sm & ok]),
                      "share_changed_control_erase": cc.boot_share(ch_c[sm & ok]),
                      "paired_difference": cc.boot_share(ch_b[sm & ok].astype(float) - ch_c[sm & ok].astype(float)),
                      "share_ref_opacity": cc.boot_share(p_ref[sm] == 1)}
        st = e["all"]["share_changed_box_erase_control_subset"]["value"]
        sc = e["all"]["share_changed_control_erase"]["value"]
        e["rule_share_below_half"] = e["all"]["share_changed_box_erase"]["value"] < 0.5
        e["rule_not_above_control"] = st <= sc
        e["context_reliant"] = bool(e["rule_share_below_half"] or e["rule_not_above_control"])
        res["erase"][role] = e

    # ---------------- 2. Grad-CAM inside the boxes (sender only)
    m, cfg, _ = models["sender"]
    _, up, _, _ = gradcam_batched(m, cfg["role"], to_tensor(ref).to(dev), out_size=S)
    up = up.numpy()
    tot = up.reshape(len(up), -1).sum(1)
    inside = (up * masks).reshape(len(up), -1).sum(1)
    area = masks.reshape(len(masks), -1).mean(1)
    valid = pos & (tot > 0)
    ratio = np.full(len(y), np.nan); ratio[valid] = (inside[valid] / tot[valid]) / area[valid]
    res["gradcam_sender"] = {"n_zero_cam_opacity": int((pos & (tot == 0)).sum())}
    for sub, msk in subsets.items():
        r = ratio[valid & msk]
        res["gradcam_sender"][sub] = {"ratio_median": cc.boot_median(r), "ratio_mean": cc.boot_share(r),
                                      "share_ratio_above_1": cc.boot_share(r > 1)}

    # ---------------- 3. flat-image floor (evaluator)
    m, cfg, _ = models["evaluator"]
    flat = np.stack([np.full((S, S), v, np.uint8) for v in FLAT_LEVELS])
    pf = predict(m, to_tensor(flat).to(dev))
    ref_label = preds["evaluator"][0].argmax(1)
    res["flat_floor"] = {"levels": {str(v): {"pred": int(pf[k].argmax()), "p_opacity": float(pf[k, 1])}
                                    for k, v in enumerate(FLAT_LEVELS)},
                         "reference_label_counts": {sub: {"no_opacity": int((ref_label[msk] == 0).sum()),
                                                          "opacity": int((ref_label[msk] == 1).sum())}
                                                    for sub, msk in subsets.items()},
                         "implied_floor": {"per_class_agreement": "1.0 for the predicted class, 0.0 for the other",
                                           "class_balanced_agreement": 0.5, "auc": 0.5}}

    # ---------------- 4. capture tests (opacity images)
    _, cam_up, _, _ = gradcam_batched(models["sender"][0], "sender", to_tensor(ref).to(dev), out_size=S)
    W = {"variance": block_weights(variance_map(ref)), "gradcam": block_weights(normalise_max(cam_up.numpy())),
         "expert_boxes": block_weights(masks.astype(float))}
    n, g = len(y), S // 8
    W["random"] = np.random.default_rng(RANDOM_SEED).random((n, g, g))
    B = np.array([jb.parse(jb.encode(im, 75)).B for im in x_raw])
    (OUTPUTS / "importance").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUTS / "importance" / f"rsna_{S}{a.suffix}_test.npz", labels=y, view=view, B=B,
                        **{f"w_{k}": v for k, v in W.items() if k != "random"})
    region_blocks = masks.reshape(n, g, 8, g, 8).any(axis=(2, 4))
    nrb = region_blocks.reshape(n, -1).sum(1)
    res["capture_topk"], res["capture_budget"] = {}, {}
    for p in BUDGETS:
        k = int(round(p * g * g))
        for s, w in W.items():
            sel = s4.top_k_masks(w, k, TIE_SEED)
            share = np.full(n, np.nan); share[pos] = (sel & region_blocks)[pos].reshape(pos.sum(), -1).sum(1) / nrb[pos]
            res["capture_topk"][f"{int(p * 100)}%/{s}"] = {sub: cc.boot_share(share[pos & msk]) for sub, msk in subsets.items()}
    for rho in RHOS:
        for s, w in W.items():
            tie = np.random.default_rng(TIE_SEED)
            sel = np.zeros((n, g * g), bool)
            for i in np.flatnonzero(pos):
                sel[i] = select_budget(w[i].ravel(), B[i], rho, tie)
            cap = np.full(n, np.nan)
            cap[pos] = (sel[pos] & region_blocks[pos].reshape(pos.sum(), -1)).sum(1) / nrb[pos]
            res["capture_budget"][f"rho={rho}/{s}"] = {
                **{sub: cc.boot_share(cap[pos & msk]) for sub, msk in subsets.items()},
                "n_protected_blocks": cc.boot_share(sel[pos].sum(1))}
    save_json(res, OUT / f"context_capture_{S}.json")

    # ---------------- report
    L = [f"# RSNA context checks, floor and capture ({S} px)\n",
         f"Generated by `python scripts/rsna_context_capture.py --size {S}`. Test set: {n} images, {pos.sum()} with opacity. "
         "Rules fixed in IMPLEMENTATION_LOG.md (Stage 6b) before training. Values: estimate [95% bootstrap CI] (n).\n",
         f"Control region placed for {res['control_placed']} of {len(P)} opacity images.\n",
         "## 1. Erase test (opacity test images): share of predictions that change\n",
         "| Model | Subset | Box erase | Box erase (control subset) | Control erase | Paired difference |",
         "|---|---|---|---|---|---|"]
    for role, e in res["erase"].items():
        for sub in subsets:
            d = e[sub]
            L.append(f"| {role} | {sub} | {f(d['share_changed_box_erase'])} | {f(d['share_changed_box_erase_control_subset'])} | "
                     f"{f(d['share_changed_control_erase'])} | {f(d['paired_difference'])} |")
    for role, e in res["erase"].items():
        L.append(f"\n- **{role}: context-reliant = {'YES' if e['context_reliant'] else 'NO'}** "
                 f"(share < 0.5: {e['rule_share_below_half']}; not above control: {e['rule_not_above_control']}). "
                 f"Share of opacity images the model calls opacity before erasing: {f(e['all']['share_ref_opacity'])}.")
    L += ["\n## 2. Grad-CAM inside the boxes (sender only; 1.0 = no better than random)\n",
          "| Subset | Median ratio | Mean ratio | Share of images with ratio > 1 |\n|---|---|---|---|"]
    for sub in subsets:
        d = res["gradcam_sender"][sub]
        L.append(f"| {sub} | {f(d['ratio_median'])} | {f(d['ratio_mean'])} | {f(d['share_ratio_above_1'])} |")
    L += ["\n## 3. Flat-image floor (evaluator)\n", "| Grey level | Predicted | P(opacity) |\n|---|---|---|"]
    for v, d in res["flat_floor"]["levels"].items():
        L.append(f"| {v} | {['no_opacity', 'opacity'][d['pred']]} | {d['p_opacity']:.3f} |")
    L.append("\nIf every received image were flat, agreement would be 1.0 for the class the evaluator defaults to "
             "and 0.0 for the other, so class-balanced agreement = 0.5 and AUC = 0.5.")
    rlc = res["flat_floor"]["reference_label_counts"]
    L.append("Reference labels (evaluator on clean JPEG-75 test images): " +
             "; ".join(f"{sub}: no_opacity {d['no_opacity']}, opacity {d['opacity']}" for sub, d in rlc.items()) + ".\n")
    L += ["## 4a. Capture, top-k blocks (share of an image's box blocks selected; opacity images)\n",
          "| Budget | Source | All | AP | PA |\n|---|---|---|---|---|"]
    for key, d in res["capture_topk"].items():
        b, s = key.split("/")
        L.append(f"| {b} | {s} | {f(d['all'])} | {f(d['AP'])} | {f(d['PA'])} |")
    L += ["\n## 4b. Capture, qubit budget C(rho) = rho x sum B_i, c_i = B_i (opacity images) — SUPERSEDED\n", "**SUPERSEDED (30 Nov 2026):** this section uses the old cost c_i = B_i. Current values (cost c_i = 144·ceil(B_i/12) − B_i, gain-per-qubit and weight rules, all gamma, all / AP / PA): `results/rsna/capture_budget_qubit_128.md`.\n",
          "| rho | Source | All | AP | PA | Protected blocks |\n|---|---|---|---|---|---|"]
    for key, d in res["capture_budget"].items():
        r, s = key.split("/")
        L.append(f"| {r[4:]} | {s} | {f(d['all'])} | {f(d['AP'])} | {f(d['PA'])} | {d['n_protected_blocks']['value']:.1f} |")
    (OUT / f"context_capture_{S}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # example figure
    ex = np.random.default_rng(SEED).choice(np.flatnonzero(ok), 4, replace=False)
    fig, ax = plt.subplots(4, 4, figsize=(10, 10.5))
    cls = ["no_opacity", "opacity"]
    for r_, k in enumerate(ex):
        i = P[k]
        pr, pb, pc = (preds["evaluator"][j][k] for j in (1, 2, 3))
        for c_, (im, t, reg) in enumerate([(ref[i], f"reference: {cls[pr]}", regions[k]),
                                           (rb[k], f"boxes erased: {cls[pb]}", regions[k]),
                                           (rc[k], f"control erased: {cls[pc]}", ctl_regions[k])]):
            ax[r_, c_].imshow(im, cmap="gray", vmin=0, vmax=255)
            ax[r_, c_].contour(reg, levels=[0.5], colors="r", linewidths=0.6)
            ax[r_, c_].set_title(t, fontsize=7); ax[r_, c_].axis("off")
        ax[r_, 3].imshow(ref[i], cmap="gray", vmin=0, vmax=255); ax[r_, 3].imshow(up[i], cmap="jet", alpha=0.4)
        ax[r_, 3].contour(masks[i], levels=[0.5], colors="w", linewidths=0.6)
        ax[r_, 3].set_title(f"sender Grad-CAM ({view[i]})", fontsize=7); ax[r_, 3].axis("off")
    fig.suptitle("RSNA opacity test images (evaluator predictions). Red: erased region. White: expert boxes.", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / f"erase_examples_{S}.png", dpi=110)


if __name__ == "__main__":
    main()
