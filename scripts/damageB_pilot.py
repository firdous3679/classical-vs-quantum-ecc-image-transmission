"""Experiment B pilot (moving-region work package): damage-sensitivity map for classification.
Design and decision rule fixed in IMPLEMENTATION_LOG.md ("Work package: moving region") before running; D56-D58.

Damage map (sender only): for every block, 8 draws in which only that block's payload bits flip, each with
probability p_ref = p_u(gamma = 0.12); decode with the main pipeline (syntax-only detection + edge interpolation);
weight = mean absolute change of the sender's logit margin (logit of its clean-image class minus the largest other
logit), D59 (amended after the smoke test, before the pilot). The total-variation change of the softmax (the
original D56 measure) is saved alongside.
Comparison, Phase 4 design: 50 validation images, gamma 0.005 ... 0.12, rho 0.25 and 0.5, 20 runs, weight rule,
schemes none, full, shuffle, variance, fixed map (saved training-set mean Grad-CAM), Grad-CAM, damage map.
Evaluators DenseNet-121 (decision) and EfficientNet-B0. No test image is used.

Usage: python scripts/damageB_pilot.py --dataset pneumoniamnist|brisc3 [--smoke] [--workers 12]
Writes outputs/wp_moving_region/damageB_<dataset>[_smoke].npz
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from qmit import jpegblocks as jb
from qmit import qldpc as q
from qmit import transmit as tx
from qmit.conceal import conceal
from qmit.data.datasets import jpeg_roundtrip, load_split_arrays, to_tensor
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.models.nets import build_model
from qmit.selection import qubit_cost, select_greedy, select_in_order
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, get_device, git_commit

DS = {"pneumoniamnist": {"code": 0, "size": 64, "sender": "pn_sender_resnet18_jpeg75",
                         "evaluators": ["pn_evaluator_densenet121_jpeg75", "pn_evaluator2_efficientnet_b0"],
                         "per_class": [25, 25]},
      "brisc3": {"code": 1, "size": 128, "sender": "brisc3_sender_resnet18",
                 "evaluators": ["brisc3_evaluator_densenet121", "brisc3_evaluator2_efficientnet_b0"],
                 "per_class": [17, 17, 16]}}
GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
RHOS, RUNS = [0.25, 0.5], 20
SOURCES = ["variance", "fixedmap", "gradcam", "damage"]
P_REF_GAMMA, DRAWS = 0.12, 8
PICK_SEED, TIE_SEED, RANDOM_SEED, CHANNEL_SEED, EXP_CODE, DAMAGE_SEED = 0, 0, 1, 2031, 1, 2032


def settings():
    s = ["none", "full"]
    for rho in RHOS:
        s += [f"shuffle@{rho}"] + [f"{src}/weight@{rho}" for src in SOURCES]
    return s


def load_model(run, dev):
    ck = torch.load(OUTPUTS / "runs" / run / "best.pt", map_location="cpu")
    cfg = ck["config"]
    m = build_model(cfg["arch"], 3 if cfg["dataset"] == "brisc3" else 2, pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), cfg, ck["epoch"]


@torch.no_grad()
def logits_of(model, x: torch.Tensor, batch: int = 512) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i:i + batch]).float().cpu() for i in range(0, len(x), batch)]).numpy().astype(np.float64)


def margin(logits: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Logit of class c minus the largest other logit; logits (..., K), c broadcastable to logits[..., 0]."""
    lc = np.take_along_axis(logits, np.broadcast_to(c, logits.shape[:-1])[..., None], -1)[..., 0]
    other = np.where(np.arange(logits.shape[-1]) == np.broadcast_to(c, logits.shape[:-1])[..., None], -np.inf, logits)
    return lc - other.max(-1)


def damaged_images(args):
    """All 8 x nb single-block damaged versions of one image, decoded with the main pipeline."""
    j, ds_code, idx, img, p_ref = args
    enc = jb.parse(jb.encode(img))
    nb = len(enc.block_bits)
    out = np.empty((nb, DRAWS) + img.shape, np.uint8)
    nflip = np.zeros((nb, DRAWS), np.int32)
    t = time.process_time()
    for i in range(nb):
        rng = np.random.default_rng([DAMAGE_SEED, ds_code, int(idx), i])
        bits = enc.block_bits[i]
        for d in range(DRAWS):
            f = (rng.random(len(bits)) < p_ref).astype(np.uint8)
            nflip[i, d] = int(f.sum())
            rx = list(enc.block_bits)
            rx[i] = bits ^ f
            im, ok = jb.decode_image(enc, rx)
            out[i, d] = conceal(im, ok, "interp")
    return j, out, nflip, time.process_time() - t


_POOLS = {}


def job(args):
    j, ds_code, idx, img, masks, gammas, runs = args
    enc = jb.parse(jb.encode(img))
    G, R, S = len(gammas), runs, len(masks)
    ims = np.empty((G, R, S) + img.shape, np.uint8)
    cnt = np.zeros((G, R, S, 3), np.int16)
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool = _POOLS[g]
        for r in range(runs):
            draw = tx.draw_channel(enc, q.p_unprotected(g), len(pool),
                                   np.random.default_rng([CHANNEL_SEED, EXP_CODE, ds_code, int(idx), round(10000 * g), r]))
            for si in range(S):
                d = tx.deliver(enc, masks[si], draw, pool)
                ims[gi, r, si] = d.image
                cnt[gi, r, si] = [d.intact.sum(), d.concealed.sum(), d.silent.sum()]
    return j, ims, cnt


def pl_values():
    out = {}
    for f in ("pl_curve.json", "pl_curve_low_gamma.json"):
        for e in json.load(open(RESULTS / "qldpc" / f))["results"].values():
            out[round(e["gamma"], 3)] = e["P_L_z"]["value"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cfg = DS[a.dataset]
    t0 = time.time()
    dev = get_device()
    sender, scfg, sep = load_model(cfg["sender"], dev)
    assert scfg["role"] == "sender"
    evs = []
    for run in cfg["evaluators"]:
        m, ecfg, eep = load_model(run, dev)
        assert ecfg["role"] == "evaluator" and ecfg["dataset"] == a.dataset
        evs.append((run, m, eep))
    data = load_split_arrays(a.dataset, cfg["size"], scfg.get("crop"))
    xv, yv = data["folds"]["val"]
    classes = data["classes"]
    del data                                                    # the test fold is never used
    K, size = len(classes), cfg["size"]
    rng = np.random.default_rng(PICK_SEED)
    picks = np.sort(np.concatenate([rng.choice(np.flatnonzero(yv == c), k, replace=False)
                                    for c, k in enumerate(cfg["per_class"])]))
    gammas, runs = GAMMAS, RUNS
    if a.smoke:
        picks, gammas, runs = picks[[0, -1]], [0.01, 0.12], 2
    x, y = xv[picks], yv[picks]
    n = len(picks)
    encs = [jb.parse(jb.encode(im)) for im in x]
    refs = np.stack([jb.decode_image(e)[0] for e in encs])
    pillow_equal = int(sum(np.array_equal(r, p) for r, p in zip(refs, jpeg_roundtrip(x, 75))))
    B = np.array([e.B for e in encs])
    nb = B.shape[1]; g8 = int(np.sqrt(nb))

    # ---- Grad-CAM (timed per image, batch of 1) and the fixed map
    fixed = np.load(OUTPUTS / "importance" / f"{a.dataset}_fixed_map_train.npy")
    xt = to_tensor(refs).to(dev)
    gradcam_batched(sender, "sender", xt[:1], out_size=size, batch=1)            # warm-up
    t = time.time()
    for i in range(n):
        gradcam_batched(sender, "sender", xt[i:i + 1], out_size=size, batch=1)
    if dev.type == "mps":
        torch.mps.synchronize()
    gradcam_s_per_image = (time.time() - t) / n
    _, cam, cam_pred, _ = gradcam_batched(sender, "sender", xt, out_size=size)

    # ---- damage-sensitivity map (sender only)
    p_ref = q.p_unprotected(P_REF_GAMMA)
    l0 = logits_of(sender, xt)
    c0 = l0.argmax(1)
    m0 = margin(l0, c0)
    p0 = predict(sender, xt)
    change = np.empty((n, nb, DRAWS), np.float64)          # |margin change| (D59)
    change_tv = np.empty((n, nb, DRAWS), np.float32)       # softmax total variation (D56, saved for reference)
    nflip = np.empty((n, nb, DRAWS), np.int32)
    decode_cpu_s = np.empty(n)
    fwd_s = 0.0
    t_dmg = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for j, ims, nf, cpu in ex.map(damaged_images, [(j, cfg["code"], int(picks[j]), x[j], p_ref) for j in range(n)],
                                      chunksize=1):
            tf = time.time()
            lg = logits_of(sender, to_tensor(ims.reshape(-1, size, size)).to(dev)).reshape(nb, DRAWS, K)
            fwd_s += time.time() - tf
            change[j] = np.abs(margin(lg, c0[j]) - m0[j])
            e = np.exp(lg - lg.max(-1, keepdims=True)); p = e / e.sum(-1, keepdims=True)
            change_tv[j] = 0.5 * np.abs(p - p0[j]).sum(-1)
            nflip[j], decode_cpu_s[j] = nf, cpu
    damage_wall_s = time.time() - t_dmg
    damage_w = change.mean(2).reshape(n, g8, g8)

    W = {"gradcam": block_weights(normalise_max(cam.numpy())), "variance": block_weights(variance_map(refs)),
         "fixedmap": np.repeat(fixed[None], n, 0), "damage": damage_w}
    U = np.random.default_rng(RANDOM_SEED).random((n, g8, g8))
    sets = settings()
    cost = qubit_cost(B)
    masks = np.zeros((len(sets), n, nb), bool)                 # weight rule: independent of gamma
    for si, s in enumerate(sets):
        if s == "full":
            masks[si] = True
        elif s != "none":
            name, rho = s.split("@"); budget = cost.sum(1) * float(rho)
            if name == "shuffle":
                for i in range(n):
                    masks[si, i] = select_in_order(np.argsort(-U[i].ravel(), kind="stable"), cost[i], budget[i])
            else:
                tie = np.random.default_rng(TIE_SEED)
                for i in range(n):
                    masks[si, i] = select_greedy(W[name.split("/")[0]][i].ravel(), cost[i], budget[i], tie)
    used = (masks * cost[None]).sum(2)
    budget = np.array([cost.sum(1) * float(s.split("@")[1]) if "@" in s else np.full(n, np.nan) for s in sets])

    ref_prob = np.stack([predict(m, xt) for _, m, _ in evs])
    flat = np.stack([np.full((size, size), v, np.uint8) for v in [0, 32, 64, 96, 128, 160, 192, 224, 255]])
    flat_prob = np.stack([predict(m, to_tensor(flat).to(dev)) for _, m, _ in evs])

    G, R, S = len(gammas), runs, len(sets)
    prob = np.empty((len(evs), n, G, R, S, K), np.float32)
    cnt = np.empty((n, G, R, S, 3), np.int16)
    with ProcessPoolExecutor(a.workers) as ex:
        for done, (j, ims, c) in enumerate(ex.map(job, [(j, cfg["code"], int(picks[j]), x[j], masks[:, j], gammas, runs)
                                                        for j in range(n)], chunksize=1)):
            fl = to_tensor(ims.reshape(-1, size, size)).to(dev)
            for e, (_, m, _) in enumerate(evs):
                prob[e, j] = predict(m, fl).reshape(G, R, S, K)
            cnt[j] = c
            if done % 10 == 0 or done == n - 1:
                print(f"{done + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)

    compute = {"decodes_per_image": nb * DRAWS, "sender_forward_passes_per_image": nb * DRAWS + 1,
               "gradcam_passes_per_image": "1 forward + 1 backward",
               "damage_decode_cpu_s_per_image_mean": float(decode_cpu_s.mean()),
               "damage_sender_forward_s_per_image_mean": fwd_s / n,
               "damage_wall_s_per_image_12_workers": damage_wall_s / n,
               "gradcam_s_per_image_batch1": gradcam_s_per_image, "device": str(dev)}
    out = OUTPUTS / "wp_moving_region"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"damageB_{a.dataset}{'_smoke' if a.smoke else ''}.npz",
        git_commit=git_commit(), dataset=a.dataset, classes=np.array(classes), sender=cfg["sender"], sender_epoch=sep,
        evaluators=np.array([e[0] for e in evs]), evaluator_epochs=np.array([e[2] for e in evs]), val_index=picks, y=y,
        gammas=np.array(gammas), rhos=np.array(RHOS), runs=runs, settings=np.array(sets), B=B, n_blocks=nb,
        pillow_equal=pillow_equal, P_L=np.array([pl_values()[round(g, 3)] for g in gammas]), p_ref=p_ref,
        draws=DRAWS, damage_change=change, damage_change_tv=change_tv, sender_clean_margin=m0, damage_nflip=nflip, sender_clean_prob=p0, sender_pred=cam_pred.numpy(),
        weights_gradcam=W["gradcam"], weights_variance=W["variance"], weights_fixedmap=fixed, weights_damage=damage_w,
        random_u=U, masks_packed=np.packbits(masks, axis=-1), qubits_used=used, budget=budget, ref_prob=ref_prob,
        flat_prob=flat_prob, prob=prob, counts=cnt, compute=json.dumps(compute), sim_seconds=time.time() - t0)
    print(f"done in {time.time() - t0:.0f} s; Pillow-equal {pillow_equal}/{n}; compute {compute}")


if __name__ == "__main__":
    main()
