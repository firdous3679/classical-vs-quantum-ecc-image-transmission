"""Phase 4 pilot simulation: [[144,12,12]] code with BP+OSD (codeword pools), PneumoniaMNIST VALIDATION images.
Rules and settings: DECISIONS.md D23-D24, D29-D31, D35-D46; decision rules in IMPLEMENTATION_LOG.md (Phase 4),
all fixed before running. Analysed by scripts/phase4_summary.py.

- 50 validation images (25 normal, 25 pneumonia), seed 0. Test set untouched.
- gamma = 0.005 ... 0.12 (lambda 0), rho = 0.25 and 0.5, 20 channel runs, shared random numbers (D41).
- Sources: Grad-CAM (sender), variance, random (seed 1), fixed map (training-set mean Grad-CAM); each under the
  gain-per-qubit rule and the weight rule. Shuffle (true random). References: none, full.
- Pipelines: main (syntax-only detection) and checksum (CRC-16 on the quantum channel); both edge interpolation.

Usage: python scripts/phase4_pilot.py [--smoke] [--workers 12]
Writes outputs/phase4/pilot_sim[_smoke].npz and outputs/importance/pn_fixed_map_train.npy
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from skimage.metrics import structural_similarity

from qmit import jpegblocks as jb
from qmit import qldpc as q
from qmit import transmit as tx
from qmit.data.datasets import jpeg_roundtrip, to_tensor
from qmit.evaluate import load_run
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.selection import corruption_probs, qubit_cost, select_greedy, select_in_order
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, get_device, git_commit

SENDER, EVALUATOR = "pn_sender_resnet18_jpeg75", "pn_evaluator_densenet121_jpeg75"
GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
RHOS, RUNS, N_PER_CLASS = [0.25, 0.5], 20, 25
SOURCES, RULES, PIPES = ["gradcam", "variance", "random", "fixedmap"], ["gain", "weight"], ["main", "checksum"]
PICK_SEED, TIE_SEED, RANDOM_SEED, CHANNEL_SEED, CRC_BITS = 0, 0, 1, 2029, 16
FLAT_LEVELS = [0, 32, 64, 96, 128, 160, 192, 224, 255]


def scheme_names():
    s = ["none", "full"]
    for rho in RHOS:
        s.append(f"shuffle@{rho}")
        s += [f"{src}/{rule}@{rho}" for src in SOURCES for rule in RULES]
    return s


def pl_values():
    out = {}
    for f in ("pl_curve.json", "pl_curve_low_gamma.json"):
        for e in json.load(open(RESULTS / "qldpc" / f))["results"].values():
            out[round(e["gamma"], 3)] = e["P_L_z"]["value"]
    return out


def masks_for_all(B, W, U, PL, gammas, schemes):
    """masks[(pipe, gamma, scheme)] = bool (n, 64). Tie generator seed 0 per (pipe, gamma, rho, source, rule),
    walked over the images in sample order."""
    n = len(B)
    out = {}
    for pipe in PIPES:
        extra = CRC_BITS if pipe == "checksum" else 0
        Beff = B + extra
        cost = qubit_cost(Beff)
        for g in gammas:
            pu, pl = q.p_unprotected(g), PL[round(g, 3)]
            eu, ep = corruption_probs(Beff, pu, pl)
            for s in schemes:
                if s == "none":
                    m = np.zeros((n, 64), bool)
                elif s == "full":
                    m = np.ones((n, 64), bool)
                else:
                    name, rho = s.split("@"); rho = float(rho)
                    budget = rho * qubit_cost(B).sum(1) - extra * 64          # D40: checksum qubits paid from the budget
                    m = np.zeros((n, 64), bool)
                    if name == "shuffle":
                        for i in range(n):
                            m[i] = select_in_order(np.argsort(-U[i].ravel(), kind="stable"), cost[i], budget[i])
                    else:
                        src, rule = name.split("/")
                        tie = np.random.default_rng(TIE_SEED)
                        for i in range(n):
                            w = W[src][i].ravel()
                            score = w * (eu[i] - ep[i]) / cost[i] if rule == "gain" else w
                            m[i] = select_greedy(score, cost[i], budget[i], tie)
                out[(pipe, g, s)] = m
    return out


_POOLS = {}


def job(args):
    j, vidx, img, masks, gammas, runs, schemes = args
    enc = jb.parse(jb.encode(img))
    ref = jb.decode_image(enc)[0]
    G, R, P, S = len(gammas), runs, len(PIPES), len(schemes)
    ims = np.empty((G, R, P, S, 64, 64), np.uint8)
    cnt = np.zeros((G, R, P, S, 7), np.int16)     # intact, concealed, silent, payload_damaged, check_damaged, false_alarm, missed
    qual = np.zeros((G, R, P, S, 4), np.float32)  # mse_ref, mse_orig, ssim_ref, ssim_orig
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool = _POOLS[g]
        for r in range(runs):
            draw = tx.draw_channel(enc, q.p_unprotected(g), len(pool), np.random.default_rng(
                [CHANNEL_SEED, int(vidx), round(10000 * g), r]))
            for pi, pipe in enumerate(PIPES):
                for si, s in enumerate(schemes):
                    d = tx.deliver(enc, masks[(pipe, g, s)], draw, pool, checksum=(pipe == "checksum"))
                    ims[gi, r, pi, si] = d.image
                    cnt[gi, r, pi, si] = [d.intact.sum(), d.concealed.sum(), d.silent.sum(), d.payload_damaged.sum(),
                                          d.check_damaged.sum(), (~d.payload_damaged & ~d.accepted).sum(),
                                          (d.payload_damaged & d.accepted).sum()]
                    a = d.image.astype(np.float64)
                    qual[gi, r, pi, si] = [((a - ref) ** 2).mean(), ((a - img) ** 2).mean(),
                                           structural_similarity(d.image, ref, data_range=255),
                                           structural_similarity(d.image, img, data_range=255)]
    return j, ims, cnt, qual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    dev = get_device()
    sender, scfg, data, sep = load_run(SENDER, "best", dev)
    evaluator, ecfg, _, eep = load_run(EVALUATOR, "best", dev)
    assert scfg["role"] == "sender" and ecfg["role"] == "evaluator"
    xv, yv = data["folds"]["val"]
    xt, _ = data["folds"]["train"]

    # sample (D35)
    rng = np.random.default_rng(PICK_SEED)
    picks = np.sort(np.concatenate([rng.choice(np.flatnonzero(yv == c), N_PER_CLASS, replace=False) for c in (0, 1)]))
    gammas, runs, schemes = GAMMAS, RUNS, scheme_names()
    if a.smoke:
        picks, gammas, runs = picks[[0, -1]], [0.01, 0.12], 2
    x, y = xv[picks], yv[picks]
    encs = [jb.parse(jb.encode(im)) for im in x]
    refs = np.stack([jb.decode_image(e)[0] for e in encs])
    B = np.array([e.B for e in encs])

    # importance (sender only), fixed map from the training set (D36)
    fm_path = OUTPUTS / "importance" / "pn_fixed_map_train.npy"
    if fm_path.exists() and not a.smoke:
        fixed = np.load(fm_path)
    else:
        _, cam_tr, _, _ = gradcam_batched(sender, "sender", to_tensor(jpeg_roundtrip(xt, 75)).to(dev), out_size=64)
        fixed = block_weights(normalise_max(cam_tr.numpy()).mean(0, keepdims=True))[0]
        if not a.smoke:
            np.save(fm_path, fixed)
    _, cam, cam_pred, _ = gradcam_batched(sender, "sender", to_tensor(refs).to(dev), out_size=64)
    W = {"gradcam": block_weights(normalise_max(cam.numpy())), "variance": block_weights(variance_map(refs)),
         "random": np.random.default_rng(RANDOM_SEED).random((len(picks), 8, 8)),
         "fixedmap": np.repeat(fixed[None], len(picks), 0)}
    U = W["random"]

    # reference labels and the flat-image floor (evaluator)
    ref_prob = predict(evaluator, to_tensor(refs).to(dev))
    flat_prob = predict(evaluator, to_tensor(np.stack([np.full((64, 64), v, np.uint8) for v in FLAT_LEVELS])).to(dev))

    PL = pl_values()
    masks = masks_for_all(B, W, U, PL, gammas, schemes)
    used = {k: (m * qubit_cost(B + (CRC_BITS if k[0] == "checksum" else 0))).sum(1) for k, m in masks.items()}

    G, R, P, S = len(gammas), runs, len(PIPES), len(schemes)
    prob = np.empty((len(picks), G, R, P, S, 2), np.float32)
    cnt = np.empty((len(picks), G, R, P, S, 7), np.int16)
    qual = np.empty((len(picks), G, R, P, S, 4), np.float32)
    jobs = [(j, int(picks[j]), x[j], {k: m[j] for k, m in masks.items()}, gammas, runs, schemes) for j in range(len(picks))]
    with ProcessPoolExecutor(a.workers) as ex:
        for done, (j, ims, c, qu) in enumerate(ex.map(job, jobs, chunksize=1)):
            prob[j] = predict(evaluator, to_tensor(ims.reshape(-1, 64, 64)).to(dev)).reshape(G, R, P, S, 2)
            cnt[j], qual[j] = c, qu
            print(f"{done + 1}/{len(picks)} images, {time.time() - t0:.0f} s", flush=True)

    (OUTPUTS / "phase4").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUTS / "phase4" / f"pilot_sim{'_smoke' if a.smoke else ''}.npz",
        git_commit=git_commit(), sender=SENDER, sender_epoch=sep, evaluator=EVALUATOR, evaluator_epoch=eep,
        picks=picks, y=y, gammas=np.array(gammas), rhos=np.array(RHOS), runs=runs, schemes=np.array(schemes),
        pipes=np.array(PIPES), B=B, ref_prob=ref_prob, sender_pred=cam_pred.numpy(), flat_levels=np.array(FLAT_LEVELS),
        flat_prob=flat_prob, fixed_map=fixed, P_L=np.array([PL[round(g, 3)] for g in gammas]),
        protected_blocks=np.array([[[masks[(p, g, s)].sum(1) for s in schemes] for g in gammas] for p in PIPES]),
        qubits_used=np.array([[[used[(p, g, s)] for s in schemes] for g in gammas] for p in PIPES]),
        budget_main=np.array([rho * qubit_cost(B).sum(1) for rho in RHOS]),
        prob=prob, counts=cnt, quality=qual, sim_seconds=time.time() - t0)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
