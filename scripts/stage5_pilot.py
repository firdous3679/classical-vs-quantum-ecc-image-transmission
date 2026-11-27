"""Stage 5 pilot: IDEAL CODE, PILOT ONLY, NOT FOR THE PAPER.

Protected blocks arrive without error. Each bit of an unprotected block's payload flips
independently with p_u = 0.5 * (1 - sqrt(1 - gamma)).
Detection: "syntax" = a block is lost only if it fails to decode; "crc" = a block is also lost if
its 16-bit checksum (sent on the error-free classical side channel) fails, modelled as perfect
detection of any bit error. Lost blocks are concealed with the chosen fill rule.
The same bit-flip pattern (seeded per image, gamma and run) is used for every scheme and rho,
so schemes differ only in which blocks they protect.

Usage:
  python scripts/stage5_pilot.py --dataset brisc3 --detect syntax --fill mean [--smoke]
Writes results/stage5_pilot/pilot_<dataset>_<detect>_<fill>[_smoke].{json,md}
"""
import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from qmit import jpegblocks as jb
from qmit.conceal import conceal
from qmit.data.datasets import load_split_arrays, to_tensor
from qmit.evaluate import load_run
from qmit.selection import select_budget
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, get_device, run_metadata, save_json

LABEL = "IDEAL CODE, PILOT ONLY, NOT FOR THE PAPER"
OUT = RESULTS / "stage5_pilot"
GAMMAS, RHOS, RUNS, N_IMG = [0.01, 0.02, 0.04, 0.08, 0.12], [0.1, 0.3], 10, 50
EVAL = {"pneumoniamnist": "pn_evaluator_densenet121_jpeg75", "brisc3": "brisc3_evaluator_densenet121"}
SIZES = {"pneumoniamnist": 64, "brisc3": 128}
PICK_SEED, TIE_SEED, N_BOOT, BOOT_SEED = 0, 0, 2000, 12345


def p_u(gamma):
    return 0.5 * (1 - np.sqrt(1 - gamma))


def spread_weights(n_blocks):
    """'spread': same qubit budget, blocks spread evenly over the image. Rank blocks by the bit-reversed raster index, so any prefix is spread evenly."""
    bits = int(np.ceil(np.log2(n_blocks)))
    rev = np.array([int(format(i, f"0{bits}b")[::-1], 2) for i in range(n_blocks)])
    return -rev.astype(float)                      # larger weight = earlier


def pick_images(ds, y):
    rng = np.random.default_rng(PICK_SEED)
    if ds == "brisc3":
        return np.sort(rng.choice(np.flatnonzero(y == 1), N_IMG, replace=False))   # meningioma = label 1
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), N_IMG // 2, replace=False) for c in (0, 1)]))


def simulate_image(args):
    """All schemes x rho x gamma x runs for one image. Returns received images and block stats."""
    ds, i, img, W, schemes, fill_rule, detect, runs, gammas = args
    enc = jb.parse(jb.encode(img, 75))
    Bv = enc.B
    nb = len(Bv)
    out = {}
    for g_idx, gamma in enumerate(gammas):
        for run in range(runs):
            seed = zlib.crc32(f"{ds}|{i}|{g_idx}|{run}".encode())
            rng = np.random.default_rng(seed)
            flips = [rng.random(b) < p_u(gamma) for b in Bv]
            for rho in RHOS:
                for s in schemes:
                    if s == "none":
                        sel = np.zeros(nb, bool)
                    else:
                        if s == "random":
                            w = np.random.default_rng(zlib.crc32(f"rand|{ds}|{i}|{run}".encode())).random(nb)
                        else:
                            w = W[s]
                        sel = select_budget(w, Bv, rho, np.random.default_rng(TIE_SEED))
                    rx = [b if sel[k] else b ^ flips[k] for k, b in enumerate(enc.block_bits)]
                    dec, ok = jb.decode_image(enc, rx)
                    corrupted = np.array([(not sel[k]) and flips[k].any() for k in range(nb)])
                    trusted = ok if detect == "syntax" else ok & ~corrupted
                    n_unprot = int((~sel).sum())
                    intact_share = float(((~sel) & ~corrupted).sum() / n_unprot) if n_unprot else np.nan
                    out[(gamma, rho, s, run)] = (conceal(dec, trusted, fill_rule), int((~ok).sum()),
                                                  int(corrupted.sum()), int(sel.sum()), int((~trusted).sum()),
                                                  intact_share)
    return i, out


def boot(x, stat=np.mean):
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    lo, hi = np.percentile(b, [2.5, 97.5], method="nearest")   # no interpolation, so inf (no error) is kept
    return {"value": float(stat(x)), "ci95_low": float(lo), "ci95_high": float(hi), "n": int(len(x))}


def psnr(mse):
    return np.where(mse > 0, 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12)), np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SIZES))
    ap.add_argument("--detect", required=True, choices=["syntax", "crc"])
    ap.add_argument("--fill", required=True, choices=["mean", "interp"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ds = a.dataset
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    model, cfg, data, ep = load_run(EVAL[ds], "best", dev)
    assert cfg["role"] == "evaluator"
    x_test, y_test = data["folds"]["test"]
    imp = np.load(OUTPUTS / "importance" / f"{ds}_test.npz")
    assert np.array_equal(imp["labels"], y_test)
    masks = None
    if ds == "brisc3":
        sel_t = (data["index"].fold == "test").to_numpy()
        masks = data["arrays"]["masks"][sel_t].astype(bool)
    picks = pick_images(ds, y_test)
    runs, gammas = (RUNS, GAMMAS)
    if a.smoke:
        picks, runs, gammas = picks[:2], 1, GAMMAS[-1:]
    schemes = ["none", "random", "variance", "gradcam"] + (["expert_mask"] if ds == "brisc3" else [])
    schemes += ["spread"]

    jobs = []
    for i in picks:
        W = {"variance": imp["w_variance"][i].ravel(), "gradcam": imp["w_gradcam"][i].ravel()}
        if ds == "brisc3":
            W["expert_mask"] = imp["w_expert_mask"][i].ravel()
        nb = W["variance"].size
        W["spread"] = spread_weights(nb)
        jobs.append((ds, int(i), x_test[i], W, schemes, a.fill, a.detect, runs, gammas))

    # reference = our own error-free decode of the per-block JPEG
    refs = {int(i): jb.decode_image(jb.parse(jb.encode(x_test[i], 75)))[0] for i in picks}
    ref_pred = {i: p for i, p in zip(refs, predict(model, to_tensor(np.stack(list(refs.values()))).to(dev)).argmax(1))}
    # sanity: libjpeg-decoded JPEG-75 vs our decode, evaluator predictions
    from qmit.data.datasets import jpeg_roundtrip
    lib_pred = predict(model, to_tensor(jpeg_roundtrip(x_test[picks], 75)).to(dev)).argmax(1)
    ref_vs_lib_mismatch = int((lib_pred != np.array([ref_pred[int(i)] for i in picks])).sum())

    rows = []          # one row per (image, gamma, rho, scheme, run)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, out in ex.map(simulate_image, jobs):
            keys = list(out)
            ims = np.stack([out[k][0] for k in keys])
            preds = predict(model, to_tensor(ims).to(dev)).argmax(1)
            ref = refs[i].astype(float)
            for k, im, p in zip(keys, ims, preds):
                d2 = (im.astype(float) - ref) ** 2
                row = {"image": i, "gamma": k[0], "rho": k[1], "scheme": k[2], "run": k[3],
                       "agree": int(p == ref_pred[i]), "mse": float(d2.mean()),
                       "failed_blocks": out[k][1], "corrupted_blocks": out[k][2], "protected_blocks": out[k][3],
                       "concealed_blocks": out[k][4], "intact_share_unprotected": out[k][5]}
                if masks is not None:
                    row["mse_mask"] = float(d2[masks[i]].mean())
                rows.append(row)

    import pandas as pd
    df = pd.DataFrame(rows)
    suffix = f"_{a.detect}_{a.fill}" + ("_smoke" if a.smoke else "")
    (OUTPUTS / "stage5").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS / "stage5" / f"pilot_{ds}{suffix}_rows.csv", index=False)
    # per-image summaries, then bootstrap over images
    res = {"label": LABEL, "meta": run_metadata(), "dataset": ds, "evaluator": EVAL[ds], "evaluator_epoch": ep,
           "images": [int(i) for i in picks], "image_classes": [int(y_test[i]) for i in picks],
           "gammas": gammas, "p_u": {str(g): float(p_u(g)) for g in gammas}, "rhos": RHOS, "runs": runs,
           "schemes": schemes, "detect": a.detect, "fill": a.fill,
           "checksum_side_channel_bits_per_image": (16 * (SIZES[ds] // 8) ** 2) if a.detect == "crc" else 0,
           "selection_mask_side_channel_bits_per_image": (SIZES[ds] // 8) ** 2,
           "reference": "our own error-free decode of the restart-marker JPEG-75 file",
           "reference_vs_libjpeg_prediction_mismatches": ref_vs_lib_mismatch, "results": {}}
    for (g, r, s), grp in df.groupby(["gamma", "rho", "scheme"]):
        per_img = grp.groupby("image").agg(agree=("agree", "mean"), mse=("mse", "mean"),
                                           failed=("failed_blocks", "mean"), corrupted=("corrupted_blocks", "mean"),
                                           protected=("protected_blocks", "mean"),
                                           concealed=("concealed_blocks", "mean"),
                                           intact=("intact_share_unprotected", "mean"),
                                           **({"mse_mask": ("mse_mask", "mean")} if masks is not None else {}))
        e = {"agreement": boot(per_img.agree), "psnr_whole_median": boot(psnr(per_img.mse.to_numpy()), np.median),
             "protected_blocks": boot(per_img.protected), "corrupted_blocks": boot(per_img.corrupted),
             "undecodable_blocks": boot(per_img.failed), "concealed_blocks": boot(per_img.concealed),
             "intact_share_of_unprotected_blocks": boot(per_img.intact.dropna()) if per_img.intact.notna().any() else None,
             "share_image_runs_error_free_whole": float((grp.mse == 0).mean())}
        if masks is not None:
            e["psnr_mask_median"] = boot(psnr(per_img.mse_mask.to_numpy()), np.median)
            e["share_image_runs_error_free_mask"] = float((grp.mse_mask == 0).mean())
        res["results"][f"gamma={g}/rho={r}/{s}"] = e
    save_json(res, OUT / f"pilot_{ds}{suffix}.json")

    f = lambda d: f"{d['value']:.3f} [{d['ci95_low']:.3f}, {d['ci95_high']:.3f}]"
    fp = lambda d: f"{d['value']:.1f} [{d['ci95_low']:.1f}, {d['ci95_high']:.1f}]"
    L = [f"# Stage 5 pilot: {ds} — {LABEL}\n",
         f"Generated by `python scripts/stage5_pilot.py --dataset {ds} --detect {a.detect} --fill {a.fill}"
         f"{' --smoke' if a.smoke else ''}`. {len(picks)} test images, {runs} channel runs each. Evaluator `{EVAL[ds]}`. "
         "Agreement = evaluator label on the received image equals its label on the error-free JPEG-75 image. "
         "PSNR against the error-free JPEG-75 image; median over images of the per-image PSNR "
         "(MSE averaged over runs; inf = no error). Values: estimate [95% bootstrap CI over images].\n",
         f"Evaluator predictions that differ between our error-free decode and libjpeg's: {ref_vs_lib_mismatch} "
         f"of {len(picks)}.\n",
         "| gamma | p_u | rho | Scheme | Agreement | Whole-image PSNR (dB) | " +
         ("Mask PSNR (dB) | Mask error-free runs | " if masks is not None else "") +
         "Intact share of unprotected blocks | Protected blocks | Undecodable blocks | Concealed blocks |",
         "|---|---|---|---|---|---|" + ("---|---|" if masks is not None else "") + "---|---|---|---|"]
    for key, e in res["results"].items():
        g, r, s = key.split("/")
        L.append(f"| {g[6:]} | {p_u(float(g[6:])):.4f} | {r[4:]} | {s} | {f(e['agreement'])} | "
                 f"{fp(e['psnr_whole_median'])} | " +
                 (f"{fp(e['psnr_mask_median'])} | {e['share_image_runs_error_free_mask']:.2f} | " if masks is not None else "") +
                 (f"{e['intact_share_of_unprotected_blocks']['value']:.3f} | " if e['intact_share_of_unprotected_blocks'] else "– | ") +
                 f"{e['protected_blocks']['value']:.1f} | {e['undecodable_blocks']['value']:.1f} | "
                 f"{e['concealed_blocks']['value']:.1f} |")
    (OUT / f"pilot_{ds}{suffix}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
