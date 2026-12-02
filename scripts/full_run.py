"""Full experiments: [[144,12,12]] code (BP+OSD codeword pools), PneumoniaMNIST and BRISC, two evaluators.
Configuration frozen in IMPLEMENTATION_LOG.md ("Full experiments — approved and frozen") before any test-set run;
decisions D47-D50. Saves the outcome of every image and every run (rule 3); analysed by scripts/full_summary.py.

Usage:
  python scripts/full_run.py --dataset brisc3 --split val --n-per-class 10      # BRISC check (30 validation images)
  python scripts/full_run.py --dataset pneumoniamnist --split test               # full test set
  python scripts/full_run.py --dataset brisc3 --split test
  python scripts/full_run.py --dataset rsna --split val --n-per-class 10 --batch-size 10   # RSNA check (10 per view x label)
  python scripts/full_run.py --dataset rsna --split test --batch-size 100                  # resumable run
  add --smoke for a 2-image, 2-gamma, 2-run code check (validation images only)
--batch-size N (RSNA run, Firdous 1 Dec 2026): images are simulated in batches of N and each finished batch is saved under
outputs/full/parts/; a restarted run loads finished batches and simulates only the rest. Every image is simulated
independently (its own seeds, masks fixed before the loop), so a resumed run gives the same file as one uninterrupted run.
Writes outputs/full/<dataset>_<split>[_smoke].npz and outputs/importance/<dataset>_fixed_map_train.npy
"""
import argparse
import hashlib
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

DS = {"pneumoniamnist": {"code": 0, "size": 64, "sender": "pn_sender_resnet18_jpeg75",
                         "evaluators": ["pn_evaluator_densenet121_jpeg75", "pn_evaluator2_efficientnet_b0"],
                         "lesion": False, "stage4": "pneumoniamnist_test.npz"},
      "brisc3": {"code": 1, "size": 128, "sender": "brisc3_sender_resnet18",
                 "evaluators": ["brisc3_evaluator_densenet121", "brisc3_evaluator2_efficientnet_b0"],
                 "lesion": True, "stage4": "brisc3_test.npz"},
      "rsna": {"code": 2, "size": 128, "sender": "rsna_sender_resnet18_128",
               "evaluators": ["rsna_evaluator_densenet121_128", "rsna_evaluator2_efficientnet_b0_128"],
               "lesion": True, "stage4": "rsna_128_test.npz", "stage4_lesion_key": "w_expert_boxes", "views": True}}
GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
RHOS, RUNS, CHECKSUM_RHO = [0.1, 0.25, 0.5], 20, 0.25
PICK_SEED, TIE_SEED, RANDOM_SEED, CHANNEL_SEED, CRC_BITS = 0, 0, 1, 2030, 16
FLAT_LEVELS = [0, 32, 64, 96, 128, 160, 192, 224, 255]


def settings(lesion: bool):
    """List of (pipeline, scheme). Scheme names: none, full, shuffle@rho, <source>/<rule>@rho."""
    s = [("main", "none"), ("main", "full")]
    srcs = ["variance", "fixedmap", "gradcam"] + (["lesion"] if lesion else [])
    for rho in RHOS:
        s.append(("main", f"shuffle@{rho}"))
        s += [("main", f"{src}/{rule}@{rho}") for src in srcs for rule in ("weight", "gain")]
    s += [("checksum", "none"), ("checksum", "full"), ("checksum", f"shuffle@{CHECKSUM_RHO}")]
    s += [("checksum", f"{src}/weight@{CHECKSUM_RHO}") for src in ("variance", "fixedmap", "gradcam")]
    return s


def pl_values():
    out = {}
    for f in ("pl_curve.json", "pl_curve_low_gamma.json"):
        for e in json.load(open(RESULTS / "qldpc" / f))["results"].values():
            out[round(e["gamma"], 3)] = e["P_L_z"]["value"]
    return out


def compute_masks(B, W, U, PL, gammas, sets):
    """masks[gamma index, setting index] = bool (n, nb). Tie generator seed 0 per (pipeline, gamma, rho, source,
    rule), walked over the images in sample order."""
    n, nb = B.shape
    out = np.zeros((len(gammas), len(sets), n, nb), bool)
    base_budget = {rho: qubit_cost(B).sum(1) * rho for rho in RHOS}
    for gi, g in enumerate(gammas):
        pu, pl = q.p_unprotected(g), PL[round(g, 3)]
        for si, (pipe, s) in enumerate(sets):
            extra = CRC_BITS if pipe == "checksum" else 0
            Beff = B + extra
            cost = qubit_cost(Beff)
            if s == "none":
                continue
            if s == "full":
                out[gi, si] = True
                continue
            name, rho = s.split("@"); rho = float(rho)
            budget = base_budget[rho] - extra * nb
            if name == "shuffle":
                for i in range(n):
                    out[gi, si, i] = select_in_order(np.argsort(-U[i].ravel(), kind="stable"), cost[i], budget[i])
                continue
            src, rule = name.split("/")
            eu, ep = corruption_probs(Beff, pu, pl)
            tie = np.random.default_rng(TIE_SEED)
            for i in range(n):
                w = W[src][i].ravel()
                score = w * (eu[i] - ep[i]) / cost[i] if rule == "gain" else w
                out[gi, si, i] = select_greedy(score, cost[i], budget[i], tie)
    return out


_POOLS = {}


def job(args):
    j, ds_code, split_code, idx, img, masks, gammas, runs, sets = args
    enc = jb.parse(jb.encode(img))
    ref = jb.decode_image(enc)[0]
    h = img.shape[0]
    G, R, S = len(gammas), runs, len(sets)
    ims = np.empty((G, R, S, h, h), np.uint8)
    cnt = np.zeros((G, R, S, 7), np.int16)   # intact, concealed, silent, payload_damaged, check_damaged, false_alarm, missed
    qual = np.zeros((G, R, S, 4), np.float32)   # mse vs JPEG, mse vs original, SSIM vs JPEG, SSIM vs original
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool = _POOLS[g]
        for r in range(runs):
            draw = tx.draw_channel(enc, q.p_unprotected(g), len(pool), np.random.default_rng(
                [CHANNEL_SEED, ds_code, split_code, int(idx), round(10000 * g), r]))
            for si, (pipe, _s) in enumerate(sets):
                d = tx.deliver(enc, masks[gi, si], draw, pool, checksum=(pipe == "checksum"))
                ims[gi, r, si] = d.image
                cnt[gi, r, si] = [d.intact.sum(), d.concealed.sum(), d.silent.sum(), d.payload_damaged.sum(),
                                  d.check_damaged.sum(), (~d.payload_damaged & ~d.accepted).sum(),
                                  (d.payload_damaged & d.accepted).sum()]
                a = d.image.astype(np.float64)
                qual[gi, r, si] = [((a - ref) ** 2).mean(), ((a - img) ** 2).mean(),
                                   structural_similarity(d.image, ref, data_range=255),
                                   structural_similarity(d.image, img, data_range=255)]
    return j, ims, cnt, qual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DS))
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--n-per-class", type=int, default=0, help="0 = every image of the split")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = no batches; N = save every N images (resumable)")
    ap.add_argument("--stop-after-batches", type=int, default=0, help="testing only: stop after simulating k new batches")
    a = ap.parse_args()
    if a.smoke:
        assert a.split == "val", "smoke runs use validation images only"
    cfg = DS[a.dataset]
    t0 = time.time()
    dev = get_device()
    sender, scfg, data, sep = load_run(cfg["sender"], "best", dev)
    assert scfg["role"] == "sender" and scfg["image_size"] == cfg["size"]
    evs = []
    for run in cfg["evaluators"]:
        m, ecfg, _, eep = load_run(run, "best", dev)
        assert ecfg["role"] == "evaluator" and ecfg["dataset"] == a.dataset and ecfg["image_size"] == cfg["size"]
        evs.append((run, m, eep))
    classes = data["classes"]
    K, size, g8 = len(classes), cfg["size"], cfg["size"] // 8
    xs, ys = data["folds"][a.split]
    masks_px = None
    sel = (data["index"].fold == a.split).to_numpy() if (cfg["lesion"] or cfg.get("views")) else None
    if cfg["lesion"]:
        masks_px = data["arrays"]["masks"][sel].astype(bool)
        assert len(masks_px) == len(ys)
    views = data["arrays"]["view"][sel] if cfg.get("views") else np.array([])

    # sample
    if a.n_per_class and cfg.get("views"):           # RSNA check: n per (view, ground truth) cell, cells AP-0, AP-1, PA-0, PA-1
        rng = np.random.default_rng(PICK_SEED)
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero((views == v) & (ys == c)), a.n_per_class, replace=False)
                                        for v in ("AP", "PA") for c in range(K)]))
    elif a.n_per_class:
        rng = np.random.default_rng(PICK_SEED)
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero(ys == c), a.n_per_class, replace=False)
                                        for c in range(K)]))
    else:
        picks = np.arange(len(ys))
    gammas, runs = GAMMAS, RUNS
    if a.smoke:
        picks, gammas, runs = picks[[0, -1]], [0.01, 0.12], 2
    x, y = xs[picks], ys[picks]
    sets = settings(cfg["lesion"])
    encs = [jb.parse(jb.encode(im)) for im in x]
    refs = np.stack([jb.decode_image(e)[0] for e in encs])
    B = np.array([e.B for e in encs])
    nb = B.shape[1]
    assert nb == g8 * g8

    # importance (sender only; the evaluators never build a map)
    fm_path = OUTPUTS / "importance" / f"{a.dataset}_fixed_map_train.npy"
    if fm_path.exists():
        fixed = np.load(fm_path)
    else:
        xt, _ = data["folds"]["train"]
        _, cam_tr, _, _ = gradcam_batched(sender, "sender", to_tensor(jpeg_roundtrip(xt, 75)).to(dev), out_size=size)
        fixed = block_weights(normalise_max(cam_tr.numpy()).mean(0, keepdims=True))[0]
        np.save(fm_path, fixed)
    _, cam, cam_pred, _ = gradcam_batched(sender, "sender", to_tensor(refs).to(dev), out_size=size)
    W = {"gradcam": block_weights(normalise_max(cam.numpy())), "variance": block_weights(variance_map(refs)),
         "fixedmap": np.repeat(fixed[None], len(picks), 0)}
    if cfg["lesion"]:
        W["lesion"] = block_weights(masks_px[picks].astype(float))
    U = np.random.default_rng(RANDOM_SEED).random((len(picks), g8, g8))
    check_stage4 = {}
    if a.split == "test" and not a.n_per_class and not a.smoke:
        s4 = np.load(OUTPUTS / "importance" / cfg["stage4"])
        check_stage4 = {"gradcam": float(np.abs(W["gradcam"] - s4["w_gradcam"]).max()),
                        "variance": float(np.abs(W["variance"] - s4["w_variance"]).max())}
        if cfg["lesion"]:
            check_stage4["lesion"] = float(np.abs(W["lesion"] - s4[cfg.get("stage4_lesion_key", "w_expert_mask")]).max())

    # references and floors, per evaluator
    ref_prob = np.stack([predict(m, to_tensor(refs).to(dev)) for _, m, _ in evs])
    flat = np.stack([np.full((size, size), v, np.uint8) for v in FLAT_LEVELS])
    flat_prob = np.stack([predict(m, to_tensor(flat).to(dev)) for _, m, _ in evs])
    pillow_equal = int(sum(np.array_equal(r, p) for r, p in zip(refs, jpeg_roundtrip(x, 75))))

    PL = pl_values()
    masks = compute_masks(B, W, U, PL, gammas, sets)       # (G, S, n, nb)
    cost_main, cost_ck = qubit_cost(B), qubit_cost(B + CRC_BITS)
    used = np.stack([[(masks[gi, si] * (cost_ck if p == "checksum" else cost_main)).sum(1)
                      for si, (p, _s) in enumerate(sets)] for gi in range(len(gammas))])          # (G, S, n)
    budget = np.stack([[(qubit_cost(B).sum(1) * float(s.split("@")[1]) - (CRC_BITS * nb if p == "checksum" else 0))
                        if "@" in s else np.full(len(picks), np.nan) for p, s in sets] for _ in gammas])

    n, G, R, S = len(picks), len(gammas), runs, len(sets)
    prob = np.empty((len(evs), n, G, R, S, K), np.float32)
    cnt = np.empty((n, G, R, S, 7), np.int16)
    qual = np.empty((n, G, R, S, 4), np.float32)
    split_code = 0 if a.split == "val" else 1
    tag = f"{a.dataset}_{a.split}{'_smoke' if a.smoke else ''}"
    bs = a.batch_size or n
    parts = OUTPUTS / "full" / "parts" / tag
    fp = hashlib.sha256(np.packbits(masks).tobytes() + picks.tobytes() + "|".join(f"{p}|{s}" for p, s in sets).encode()
                        + np.array(gammas).tobytes() + str(runs).encode()).hexdigest()[:16]   # configuration fingerprint
    new_batches = 0
    for b0 in range(0, n, bs):
        idx = np.arange(b0, min(n, b0 + bs))
        part = parts / f"batch_{b0:05d}.npz"
        if a.batch_size and part.exists():
            z = np.load(part)
            assert str(z["fingerprint"]) == fp and np.array_equal(z["images"], idx), f"{part} is from another configuration"
            prob[:, idx], cnt[idx], qual[idx] = z["prob"], z["counts"], z["quality"]
            print(f"batch {b0}: loaded from {part.name}", flush=True)
            continue
        if a.stop_after_batches and new_batches >= a.stop_after_batches:
            print(f"stopping after {new_batches} new batches (testing)", flush=True)
            return
        jobs = [(j, cfg["code"], split_code, int(picks[j]), x[j], masks[:, :, j], gammas, runs, sets) for j in idx]
        with ProcessPoolExecutor(a.workers) as ex:
            for j, ims, c, qu in ex.map(job, jobs, chunksize=1):
                flat_ims = to_tensor(ims.reshape(-1, size, size)).to(dev)
                for e, (_, m, _) in enumerate(evs):
                    prob[e, j] = predict(m, flat_ims).reshape(G, R, S, K)
                cnt[j], qual[j] = c, qu
                if j % 10 == 0 or j == n - 1:
                    print(f"{j + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)
        if a.batch_size:
            parts.mkdir(parents=True, exist_ok=True)
            tmp = parts / f"batch_{b0:05d}.tmp.npz"
            np.savez(tmp, fingerprint=fp, images=idx, prob=prob[:, idx], counts=cnt[idx], quality=qual[idx])
            tmp.rename(part)                      # atomic: a batch file is either complete or absent
            new_batches += 1

    out = OUTPUTS / "full"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{tag}.npz", views=views[picks] if len(views) else views, batch_size=a.batch_size, config_fingerprint=fp,
        git_commit=git_commit(), dataset=a.dataset, split=a.split, classes=np.array(classes),
        sender=cfg["sender"], sender_epoch=sep, evaluators=np.array([e[0] for e in evs]),
        evaluator_epochs=np.array([e[2] for e in evs]), picks=picks, y=y, gammas=np.array(gammas),
        rhos=np.array(RHOS), runs=runs, settings=np.array([f"{p}|{s}" for p, s in sets]), B=B,
        ref_prob=ref_prob, flat_levels=np.array(FLAT_LEVELS), flat_prob=flat_prob, sender_pred=cam_pred.numpy(),
        pillow_equal=pillow_equal, check_stage4=json.dumps(check_stage4), P_L=np.array([PL[round(g, 3)] for g in gammas]),
        weights_gradcam=W["gradcam"], weights_variance=W["variance"], weights_fixedmap=fixed, random_u=U,
        weights_lesion=W.get("lesion", np.zeros(0)), masks_packed=np.packbits(masks, axis=-1), n_blocks=nb,
        qubits_used=used, budget=budget, prob=prob, counts=cnt, quality=qual, sim_seconds=time.time() - t0)
    print(f"done in {time.time() - t0:.0f} s; error-free decode equal to Pillow for {pillow_equal}/{n} images; "
          f"Stage 4 weight check {check_stage4}")


if __name__ == "__main__":
    main()
