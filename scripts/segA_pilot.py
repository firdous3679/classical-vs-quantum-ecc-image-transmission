"""Experiment A pilot (moving-region work package): BRISC tumour segmentation over the [[144,12,12]] code.
Design and decision rule fixed in IMPLEMENTATION_LOG.md ("Work package: moving region") before running; D52-D55.

- 30 BRISC validation images (10 per class, seed 0; excluded from epoch selection). No test image is loaded.
- Sender U-Net (segA_sender_unet) builds the per-image map; the evaluator (segA_evaluator_fpn_effb0) only judges.
- Sources (weight rule): U-Net probability map, fixed map (mean training expert mask), variance, shuffle, expert mask.
- gamma 0.005 ... 0.12, rho 0.1 and 0.25, 20 runs, main pipeline, shared random numbers.
Saves every outcome: Dice vs clean and vs expert per (image, gamma, run, setting), block fates, evaluator masks.

Usage: python scripts/segA_pilot.py [--smoke] [--workers 12]
Writes outputs/wp_moving_region/segA_pilot[_smoke].npz
"""
import argparse
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from qmit import jpegblocks as jb
from qmit import qldpc as q
from qmit import transmit as tx
from qmit.data.datasets import jpeg_roundtrip
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.selection import qubit_cost, select_greedy, select_in_order
from qmit.utils import OUTPUTS, RESULTS, ROOT, get_device, git_commit

sp = importlib.util.spec_from_file_location("segA_train", ROOT / "scripts" / "segA_train.py")
st = importlib.util.module_from_spec(sp); sp.loader.exec_module(st)

SENDER, EVALUATOR = "segA_sender_unet", "segA_evaluator_fpn_effb0"
GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
RHOS, RUNS = [0.1, 0.25], 20
SOURCES = ["unet", "fixedmap", "variance", "expert"]
TIE_SEED, RANDOM_SEED, CHANNEL_SEED, EXP_CODE = 0, 1, 2031, 0


def settings():
    s = ["none", "full"]
    for rho in RHOS:
        s += [f"shuffle@{rho}"] + [f"{src}/weight@{rho}" for src in SOURCES]
    return s


def pl_values():
    out = {}
    for f in ("pl_curve.json", "pl_curve_low_gamma.json"):
        for e in json.load(open(RESULTS / "qldpc" / f))["results"].values():
            out[round(e["gamma"], 3)] = e["P_L_z"]["value"]
    return out


def compute_masks(B, W, U, sets, gammas):
    """Weight rule: the protection mask does not depend on gamma. Returns (S, n, nb) bool."""
    n, nb = B.shape
    cost = qubit_cost(B)
    out = np.zeros((len(sets), n, nb), bool)
    for si, s in enumerate(sets):
        if s == "none":
            continue
        if s == "full":
            out[si] = True; continue
        name, rho = s.split("@"); budget = qubit_cost(B).sum(1) * float(rho)
        if name == "shuffle":
            for i in range(n):
                out[si, i] = select_in_order(np.argsort(-U[i].ravel(), kind="stable"), cost[i], budget[i])
            continue
        src = name.split("/")[0]
        tie = np.random.default_rng(TIE_SEED)
        for i in range(n):
            out[si, i] = select_greedy(W[src][i].ravel(), cost[i], budget[i], tie)
    return out


_POOLS = {}


def job(args):
    j, idx, img, masks, gammas, runs = args
    enc = jb.parse(jb.encode(img))
    G, R, S = len(gammas), runs, len(masks)
    ims = np.empty((G, R, S) + img.shape, np.uint8)
    cnt = np.zeros((G, R, S, 3), np.int16)        # intact, concealed, silent
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool = _POOLS[g]
        for r in range(runs):
            draw = tx.draw_channel(enc, q.p_unprotected(g), len(pool),
                                   np.random.default_rng([CHANNEL_SEED, EXP_CODE, int(idx), round(10000 * g), r]))
            for si in range(S):
                d = tx.deliver(enc, masks[si], draw, pool)
                ims[gi, r, si] = d.image
                cnt[gi, r, si] = [d.intact.sum(), d.concealed.sum(), d.silent.sum()]
    return j, ims, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    dev = get_device()
    D = st.load_seg_data()
    sender, scfg, sep = st.load_segmenter(SENDER, dev)
    evaluator, ecfg, eep = st.load_segmenter(EVALUATOR, dev)
    assert scfg["role"] == "sender" and ecfg["role"] == "evaluator" and scfg["arch"] != ecfg["arch"] and scfg["seed"] != ecfg["seed"]
    picks = D["pilot"]
    gammas, runs = GAMMAS, RUNS
    if a.smoke:
        picks, gammas, runs = picks[[0, -1]], [0.01, 0.12], 2
    x, expert, y = D["val"]["x"][picks], D["val"]["m"][picks].astype(bool), D["val"]["y"][picks]
    encs = [jb.parse(jb.encode(im)) for im in x]
    refs = np.stack([jb.decode_image(e)[0] for e in encs])
    pillow_equal = int(sum(np.array_equal(r, p) for r, p in zip(refs, jpeg_roundtrip(x, 75))))
    B = np.array([e.B for e in encs])
    n, nb = B.shape
    g8 = int(np.sqrt(nb))

    # importance: sender only (the evaluator never builds a map)
    t_map = time.time()
    unet_prob = st.predict_prob(sender, refs, dev)
    t_map = time.time() - t_map
    fixed_px = D["train"]["m"].astype(np.float64).mean(0)                 # mean expert mask over the training images
    fixed = block_weights(fixed_px[None])[0]
    W = {"unet": block_weights(normalise_max(unet_prob)), "fixedmap": np.repeat(fixed[None], n, 0),
         "variance": block_weights(variance_map(refs)), "expert": block_weights(expert.astype(float))}
    U = np.random.default_rng(RANDOM_SEED).random((n, g8, g8))
    sets = settings()
    masks = compute_masks(B, W, U, sets, gammas)                            # (S, n, nb)
    used = (masks * qubit_cost(B)[None]).sum(2)
    budget = np.array([qubit_cost(B).sum(1) * float(s.split("@")[1]) if "@" in s else np.full(n, np.nan) for s in sets])

    # evaluator on the clean (error-free JPEG-75) images; clean quality of both models
    ev_clean = st.predict_prob(evaluator, refs, dev) > 0.5
    quality = {"pilot": {"sender_dice_vs_expert": float(st.dice_np(unet_prob > 0.5, expert).mean()),
                         "evaluator_dice_vs_expert": float(st.dice_np(ev_clean, expert).mean())}}
    if not a.smoke:
        xs = jpeg_roundtrip(D["val"]["x"][D["select"]], 75)
        ms = D["val"]["m"][D["select"]].astype(bool)
        quality["selection"] = {"sender_dice_vs_expert": float(st.dice_np(st.predict_prob(sender, xs, dev) > 0.5, ms).mean()),
                                "evaluator_dice_vs_expert": float(st.dice_np(st.predict_prob(evaluator, xs, dev) > 0.5, ms).mean())}

    G, R, S = len(gammas), runs, len(sets)
    dice_clean = np.empty((n, G, R, S), np.float32)
    dice_expert = np.empty((n, G, R, S), np.float32)
    area = np.empty((n, G, R, S), np.int32)
    cnt = np.empty((n, G, R, S, 3), np.int16)
    evmask = np.empty((n, G, R, S, 128 * 128 // 8), np.uint8)
    jobs = [(j, int(picks[j]), x[j], masks[:, j], gammas, runs) for j in range(n)]
    with ProcessPoolExecutor(a.workers) as ex:
        for done, (j, ims, c) in enumerate(ex.map(job, jobs, chunksize=1)):
            pm = st.predict_prob(evaluator, ims.reshape(-1, 128, 128), dev) > 0.5          # (G*R*S, H, W)
            dice_clean[j] = st.dice_np(pm, np.repeat(ev_clean[j][None], len(pm), 0)).reshape(G, R, S)
            dice_expert[j] = st.dice_np(pm, np.repeat(expert[j][None], len(pm), 0)).reshape(G, R, S)
            area[j] = pm.reshape(len(pm), -1).sum(1).reshape(G, R, S)
            evmask[j] = np.packbits(pm.reshape(G, R, S, -1), axis=-1)
            cnt[j] = c
            print(f"{done + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)

    out = OUTPUTS / "wp_moving_region"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"segA_pilot{'_smoke' if a.smoke else ''}.npz",
        git_commit=git_commit(), sender=SENDER, sender_epoch=sep, evaluator=EVALUATOR, evaluator_epoch=eep,
        val_index=picks, paths=D["val"]["path"][picks], y=y, classes=np.array(D["classes"]), gammas=np.array(gammas),
        rhos=np.array(RHOS), runs=runs, settings=np.array(sets), B=B, n_blocks=nb, pillow_equal=pillow_equal,
        P_L=np.array([pl_values()[round(g, 3)] for g in gammas]),
        weights_unet=W["unet"], weights_fixedmap=fixed, weights_variance=W["variance"], weights_expert=W["expert"],
        random_u=U, masks_packed=np.packbits(masks, axis=-1), qubits_used=used, budget=budget,
        expert_area=expert.reshape(n, -1).sum(1), evaluator_clean_area=ev_clean.reshape(n, -1).sum(1),
        evaluator_clean_packed=np.packbits(ev_clean.reshape(n, -1), axis=-1), unet_prob=unet_prob.astype(np.float16),
        dice_clean=dice_clean, dice_expert=dice_expert, evaluator_area=area, counts=cnt, evaluator_masks_packed=evmask,
        clean_quality=json.dumps(quality), unet_map_seconds=t_map, sim_seconds=time.time() - t0)
    print(f"done in {time.time() - t0:.0f} s; Pillow-equal {pillow_equal}/{n}; clean quality {quality}")


if __name__ == "__main__":
    main()
