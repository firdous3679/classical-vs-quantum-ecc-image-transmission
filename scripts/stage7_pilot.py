"""Stage 7 pilot simulation: IDEAL CODE, PILOT ONLY. Rules: IMPLEMENTATION_LOG.md, Stage 7 (fixed before running).

Per-block JPEG-75 with restart markers. Protected blocks arrive error-free. Each payload bit of an
unprotected block flips with p_u = 0.5 * (1 - sqrt(1 - gamma)). Syntax-only detection, edge-interpolation fill.
The same bit flips (seeded by dataset, image, gamma, run) are used for every scheme and rho.

Stage 7b options (rules: IMPLEMENTATION_LOG.md, Stage 7b):
  --expert-near     add the "lesion + nearby" scheme (expert_near)
  --evaluator RUN   use another evaluator run (default: the Stage 7 DenseNet-121 evaluator)
  --tag TAG         output file suffix
Without these options the script reproduces Stage 7 exactly.

Usage: python scripts/stage7_pilot.py --dataset {pneumoniamnist,brisc3,rsna} [--smoke] [--expert-near] [--evaluator RUN --tag TAG]
Writes outputs/stage7/sim_<dataset>[_<tag>][_smoke].npz (raw per-run results; analysed by stage7_summary.py)
"""
import argparse
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

from qmit import jpegblocks as jb
from qmit.conceal import conceal
from qmit.data.datasets import jpeg_roundtrip, to_tensor
from qmit.evaluate import load_run
from qmit.selection import select_budget
from qmit.train import predict
from qmit.utils import OUTPUTS, get_device, git_commit

LABEL = "IDEAL CODE, PILOT ONLY"
GAMMAS, RHOS, RUNS, N_IMG = [0.01, 0.02, 0.04, 0.08], [0.1, 0.2, 0.3], 10, 200
EVAL = {"pneumoniamnist": "pn_evaluator_densenet121_jpeg75", "brisc3": "brisc3_evaluator_densenet121",
        "rsna": "rsna_evaluator_densenet121_128"}
IMP = {"pneumoniamnist": "pneumoniamnist_test", "brisc3": "brisc3_test", "rsna": "rsna_128_test"}
EXPERT_KEY = {"brisc3": "w_expert_mask", "rsna": "w_expert_boxes"}
FLAT_LEVELS = [0, 32, 64, 96, 128, 160, 192, 224, 255]
PICK_SEED, TIE_SEED, DETECT, FILL = 0, 0, "syntax", "interp"


def p_u(gamma):
    return 0.5 * (1 - np.sqrt(1 - gamma))


def spread_weights(n_blocks):
    """Bit-reversed raster order, so any prefix of the ranking is spread evenly over the image."""
    bits = int(np.ceil(np.log2(n_blocks)))
    rev = np.array([int(format(i, f"0{bits}b")[::-1], 2) for i in range(n_blocks)])
    return -rev.astype(float)


def pick_images(ds, y, view):
    """200 test images, balanced on ground truth (RSNA: also on view), seed 0."""
    rng = np.random.default_rng(PICK_SEED)
    if ds == "rsna":
        strata = [(view == v) & (y == c) for v in ("AP", "PA") for c in (0, 1)]
    else:
        strata = [y == c for c in np.unique(y)]
    k = len(strata)
    counts = [N_IMG // k + (j < N_IMG % k) for j in range(k)]     # e.g. 67, 67, 66
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(s), n, replace=False) for s, n in zip(strata, counts)]))


def schemes_for(ds, expert_near=False):
    s = ["none", "random", "spread", "variance", "gradcam"] + (["expert"] if ds in EXPERT_KEY else [])
    return s + (["expert_near"] if expert_near and ds in EXPERT_KEY else [])


def expert_near_weights(w_expert):
    """Lesion + nearby (Stage 7b): lesion blocks first, in the 'expert' order (share of the block inside the
    lesion); then every other block by Euclidean distance between block centres to the nearest lesion block,
    nearest first. Equal values fall to the fixed tie-break order. No lesion: all zero (tie-break order)."""
    les = w_expert > 0
    if not les.any():
        return np.zeros(w_expert.size)
    dist = ndimage.distance_transform_edt(~les)            # 0 inside the lesion
    return np.where(les, w_expert, -dist).ravel()


def simulate_image(args):
    """All gamma x run x rho x scheme for one image.
    Returns received images (G, RUNS, R, S, H, W) uint8 and concealed-block counts (G, RUNS, R, S)."""
    ds, i, img, W, schemes, runs, gammas = args
    enc = jb.parse(jb.encode(img, 75))
    Bv, nb = enc.B, len(enc.B)
    G, R, S = len(gammas), len(RHOS), len(schemes)
    rx_img = np.empty((G, runs, R, S) + img.shape, np.uint8)
    conc = np.empty((G, runs, R, S), np.int32)
    # selections depend on rho, scheme and (for random) run only, never on gamma
    sels = {}
    for run in range(runs):
        for r, rho in enumerate(RHOS):
            for s, name in enumerate(schemes):
                if name == "none":
                    sels[run, r, s] = np.zeros(nb, bool)
                    continue
                w = (np.random.default_rng(zlib.crc32(f"rand|{ds}|{i}|{run}".encode())).random(nb)
                     if name == "random" else W[name])
                sels[run, r, s] = select_budget(w, Bv, rho, np.random.default_rng(TIE_SEED))
    for g, gamma in enumerate(gammas):
        for run in range(runs):
            rng = np.random.default_rng(zlib.crc32(f"{ds}|{i}|{g}|{run}".encode()))
            flips = [rng.random(b) < p_u(gamma) for b in Bv]
            none_done = None
            for r in range(R):
                for s, name in enumerate(schemes):
                    if name == "none" and none_done is not None:       # identical for every rho
                        rx_img[g, run, r, s], conc[g, run, r, s] = none_done
                        continue
                    sel = sels[run, r, s]
                    rx = [b if sel[k] else b ^ flips[k] for k, b in enumerate(enc.block_bits)]
                    dec, ok = jb.decode_image(enc, rx)                  # syntax-only detection
                    out = (conceal(dec, ok, FILL), int((~ok).sum()))
                    rx_img[g, run, r, s], conc[g, run, r, s] = out
                    if name == "none":
                        none_done = out
    return i, rx_img, conc, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(EVAL))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--expert-near", action="store_true")
    ap.add_argument("--evaluator", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ds, t0 = a.dataset, time.time()
    dev = get_device()
    ev_run = a.evaluator or EVAL[ds]
    model, cfg, data, ep = load_run(ev_run, "best", dev)
    assert cfg["dataset"] == ds
    assert cfg["role"] == "evaluator"
    x_test, y_test = data["folds"]["test"]
    imp = np.load(OUTPUTS / "importance" / f"{IMP[ds]}.npz")
    assert np.array_equal(imp["labels"], y_test)
    view = np.full(len(y_test), "", dtype="<U2")
    region = None
    if ds in ("brisc3", "rsna"):
        te = (data["index"].fold == "test").to_numpy()
        region = data["arrays"]["masks"][te].astype(bool)
    if ds == "rsna":
        view = data["arrays"]["view"][te]
        assert np.array_equal(imp["view"], view)
    picks = pick_images(ds, y_test, view)
    runs, gammas = RUNS, GAMMAS
    if a.smoke:
        picks, runs, gammas = picks[[0, -1]], 2, GAMMAS[-1:]
    schemes = schemes_for(ds, a.expert_near)

    jobs = []
    for i in picks:
        W = {"variance": imp["w_variance"][i].ravel(), "gradcam": imp["w_gradcam"][i].ravel()}
        if ds in EXPERT_KEY:
            W["expert"] = imp[EXPERT_KEY[ds]][i].ravel()
            W["expert_near"] = expert_near_weights(imp[EXPERT_KEY[ds]][i])
        W["spread"] = spread_weights(W["variance"].size)
        jobs.append((ds, int(i), x_test[i], W, schemes, runs, gammas))

    # reference = our own error-free decode of the restart-marker JPEG-75 file
    refs = np.stack([jb.decode_image(jb.parse(jb.encode(x_test[i], 75)))[0] for i in picks])
    ref_prob = predict(model, to_tensor(refs).to(dev))
    lib_prob = predict(model, to_tensor(jpeg_roundtrip(x_test[picks], 75)).to(dev))
    mismatch = int((lib_prob.argmax(1) != ref_prob.argmax(1)).sum())
    H = x_test.shape[1]
    flat = np.stack([np.full((H, H), v, np.uint8) for v in FLAT_LEVELS])
    flat_prob = predict(model, to_tensor(flat).to(dev))

    n, G, R, S, K = len(picks), len(gammas), len(RHOS), len(schemes), len(data["classes"])
    prob = np.empty((n, G, R, S, runs, K), np.float32)
    mse = np.empty((n, G, R, S), np.float64)          # MSE averaged over runs
    mse_reg = np.full((n, G, R, S), np.nan)
    conc = np.empty((n, G, R, S, runs), np.float32)   # concealed-block share
    pos = {int(i): j for j, i in enumerate(picks)}
    with ProcessPoolExecutor(a.workers) as ex:
        for done, (i, rx, cc, nb) in enumerate(ex.map(simulate_image, jobs, chunksize=1)):
            j = pos[i]
            p = predict(model, to_tensor(rx.reshape((-1, H, H))).to(dev)).reshape(G, runs, R, S, K)
            prob[j] = p.transpose(0, 2, 3, 1, 4)
            conc[j] = (cc / nb).transpose(0, 2, 3, 1)
            d2 = (rx.astype(np.float64) - refs[j].astype(np.float64)) ** 2          # (G, runs, R, S, H, W)
            mse[j] = d2.mean(axis=(4, 5)).mean(1)
            if region is not None and region[i].any():
                mse_reg[j] = d2[..., region[i]].mean(-1).mean(1)
            if done % 20 == 0:
                print(f"{ds}: {done + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)

    out = OUTPUTS / "stage7"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"sim_{ds}{'_' + a.tag if a.tag else ''}{'_smoke' if a.smoke else ''}.npz",
        label=LABEL, dataset=ds, evaluator=ev_run, evaluator_epoch=ep, git_commit=git_commit(),
        classes=np.array(data["classes"]), picks=picks, y=y_test[picks], view=view[picks],
        has_region=np.array([region is not None and region[i].any() for i in picks]),
        gammas=np.array(gammas), rhos=np.array(RHOS), schemes=np.array(schemes), runs=runs,
        ref_prob=ref_prob, lib_prob=lib_prob, ref_vs_libjpeg_mismatch=mismatch,
        flat_levels=np.array(FLAT_LEVELS), flat_prob=flat_prob,
        prob=prob, mse=mse, mse_region=mse_reg, concealed_share=conc, detect=DETECT, fill=FILL,
        sim_time_s=time.time() - t0)
    print(f"done {ds}: {n} images in {time.time() - t0:.0f} s; reference vs libjpeg label mismatches: {mismatch}")


if __name__ == "__main__":
    main()
