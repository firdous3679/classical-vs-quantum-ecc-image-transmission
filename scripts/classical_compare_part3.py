"""Part 3: uniform and selective BCH(255, k) codes vs selective rep-3 and the quantum code, image level, validation
images only (4 Dec 2026). Rules fixed before running: DECISIONS.md D70-D76.

Same images and channel draws as Part 2 (D67); BCH parity flips from a new stream (seed 4203, D72). Reuses
scripts/classical_compare_part2.py (sample, masks, repetition / quantum delivery) and src/qmit/bch.py.

Usage:
  python scripts/classical_compare_part3.py simulate --dataset pneumoniamnist [--smoke]   (also brisc3, rsna)
  python scripts/classical_compare_part3.py check
  python scripts/classical_compare_part3.py summary
"""
import argparse
import importlib.util
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from qmit import bch
from qmit import jpegblocks as jb
from qmit import qldpc as q
from qmit import transmit as tx
from qmit.conceal import conceal
from qmit.data.datasets import to_tensor
from qmit.evaluate import load_run
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.train import predict
from qmit.utils import OUTPUTS, ROOT, get_device, git_commit, run_metadata, save_json

_sp = importlib.util.spec_from_file_location("p2", ROOT / "scripts" / "classical_compare_part2.py")
P2 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(P2)
FR, S7 = P2.FR, P2.S7
PARITY_SEED, TIE_SEED = 4203, 0
P2_KEEP = ["none", "full", "quantum/fixedmap@0.25", "quantum/gradcam@0.25", "rep3/uniform", "rep3/gradcam@1.0",
           "rep3/fixedmap@1.0"]
BCH_SCHEMES = [("bch131/uniform", 131, "all"), ("bch115/uniform", 115, "all"), ("bch163/uniform", 163, "all")] + \
              [(f"bch131/{s}@eq163", 131, s) for s in ("gradcam", "fixedmap", "variance", "shuffle")]


def scheme_names():
    return P2_KEEP + [s[0] for s in BCH_SCHEMES]


def bch_extra(L, k):
    return (255 - k) * -(-int(L) // k)


def bch_masks(B, W, U):
    """Protected-block masks (S_bch, n, nb) and extra qubits (S_bch, n). Selective budget = uniform BCH(255,163) cost."""
    n, nb = B.shape
    masks = np.zeros((len(BCH_SCHEMES), n, nb), bool)
    extra = np.zeros((len(BCH_SCHEMES), n))
    for si, (name, k, src) in enumerate(BCH_SCHEMES):
        tie = np.random.default_rng(TIE_SEED)
        for i in range(n):
            if src == "all":
                m = np.ones(nb, bool)
            else:
                budget = bch_extra(B[i].sum(), 163)
                lmax = k * (budget // (255 - k))
                order = (np.argsort(-U[i].ravel(), kind="stable") if src == "shuffle"
                         else __import__("qmit.selection", fromlist=["ranking"]).ranking(W[src][i].ravel(), tie))
                m, used = np.zeros(nb, bool), 0
                for b in order:
                    if used + B[i][b] <= lmax:
                        m[b] = True
                        used += B[i][b]
            masks[si, i] = m
            extra[si, i] = bch_extra(B[i][m].sum(), k)
    return masks, extra


def deliver_bch(enc, mask, k, draw, upar, pu):
    """Systematic BCH(255,k) over the stream of protected payload bits (raster block order, last group shortened).
    Information bits use the shared unprotected flips; parity flips: upar[c, j] < p_u. Returns image, ok, damaged,
    outcome counts (codewords, detected failures, miscorrections)."""
    code = bch.get(k)
    flips = [draw.unprotected_flips[i][:len(b)].copy() for i, b in enumerate(enc.block_bits)]
    sel = np.flatnonzero(mask)
    if len(sel):
        stream = np.concatenate([flips[i] for i in sel])
        res = np.zeros_like(stream)
        n_cw = fail = mis = 0
        for c, s0 in enumerate(range(0, len(stream), k)):
            e_inf = stream[s0:s0 + k]
            e_par = (upar[c, :code.r] < pu).astype(np.uint8)
            r, out = bch.residual_info_flips(code, e_inf, e_par)
            res[s0:s0 + k] = r
            n_cw += 1; fail += out == "failure"; mis += out == "miscorrected"
        pos = 0
        for i in sel:
            B = len(enc.block_bits[i])
            flips[i] = res[pos:pos + B]
            pos += B
    else:
        n_cw = fail = mis = 0
    rx = [b ^ f for b, f in zip(enc.block_bits, flips)]
    pdam = np.array([bool(f.any()) for f in flips])
    img, ok = jb.decode_image(enc, rx)
    return conceal(img, ok, "interp"), ok, pdam, (n_cw, fail, mis)


_POOLS = {}


def job(args):
    j, ds, ds_code, idx, img, modes, bmask, gammas, runs = args
    enc = jb.parse(jb.encode(img))
    h = img.shape[0]
    G, Sm, Sb = len(gammas), modes.shape[1], bmask.shape[0]
    S = Sm + Sb
    ims = np.empty((G, runs, S, h, h), np.uint8)
    cnt = np.zeros((G, runs, S, 3), np.int16)
    bout = np.zeros((G, runs, Sb, 3), np.int32)
    n_par = -(-sum(len(b) for b in enc.block_bits) // 115) + 1
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool, pu = _POOLS[g], q.p_unprotected(g)
        for r in range(runs):
            draw = tx.draw_channel(enc, pu, len(pool), P2.channel_rng(ds, idx, g, r))
            erng = np.random.default_rng([P2.REP_SEED, ds_code, int(idx), round(10000 * g), r])
            ex = [(erng.random((4, len(b))) < pu).astype(np.uint8) for b in enc.block_bits]
            upar = np.random.default_rng([PARITY_SEED, ds_code, int(idx), round(10000 * g), r]).random((n_par, 140))
            for si in range(Sm):
                im, ok, pdam = P2.deliver_modes(enc, modes[gi, si], draw, ex, pool)
                ims[gi, r, si] = im
                cnt[gi, r, si] = [(ok & ~pdam).sum(), (~ok).sum(), (ok & pdam).sum()]
            for bi, (_name, k, _src) in enumerate(BCH_SCHEMES):
                im, ok, pdam, o = deliver_bch(enc, bmask[bi], k, draw, upar, pu)
                ims[gi, r, Sm + bi] = im
                cnt[gi, r, Sm + bi] = [(ok & ~pdam).sum(), (~ok).sum(), (ok & pdam).sum()]
                bout[gi, r, bi] = o
    return j, ims, cnt, bout


def simulate(a):
    ds, cfg = a.dataset, FR.DS[a.dataset]
    t0 = time.time()
    dev = get_device()
    sender, _, data, _ = load_run(cfg["sender"], "best", dev)
    evs = [(run, load_run(run, "best", dev)[0]) for run in cfg["evaluators"]]
    classes = data["classes"]
    K, size, g8 = len(classes), cfg["size"], cfg["size"] // 8
    xs, ys = data["folds"]["val"]
    rng = np.random.default_rng(FR.PICK_SEED)
    if cfg.get("views"):
        sel = (data["index"].fold == "val").to_numpy()
        views = data["arrays"]["view"][sel]
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero((views == v) & (ys == c)), P2.N_PER_CLASS[ds], replace=False)
                                        for v in ("AP", "PA") for c in range(K)]))
    else:
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero(ys == c), P2.N_PER_CLASS[ds], replace=False)
                                        for c in range(K)]))
    gammas, runs = P2.GAMMAS, P2.RUNS
    if a.smoke:
        picks, gammas, runs = picks[[0, -1]], [0.01, 0.12], 2
    x, y = xs[picks], ys[picks]
    encs = [jb.parse(jb.encode(im)) for im in x]
    refs = np.stack([jb.decode_image(e)[0] for e in encs])
    B = np.array([e.B for e in encs])
    fixed = np.load(OUTPUTS / "importance" / f"{ds}_fixed_map_train.npy")
    _, cam, _, _ = gradcam_batched(sender, "sender", to_tensor(refs).to(dev), out_size=size)
    W = {"gradcam": block_weights(normalise_max(cam.numpy())), "variance": block_weights(variance_map(refs)),
         "fixedmap": np.repeat(fixed[None], len(picks), 0)}
    U = np.random.default_rng(FR.RANDOM_SEED).random((len(picks), g8, g8))
    modes_all, extra_all = P2.build_modes(B, W, U, gammas)              # identical to Part 2
    p2n = [s[0] for s in P2.schemes()]
    keep = [p2n.index(s) for s in P2_KEEP]
    modes, extra_m = modes_all[:, keep], extra_all[:, keep]
    bmask, bextra = bch_masks(B, W, U)
    G = len(gammas)
    extra = np.concatenate([extra_m, np.repeat(bextra[None], G, 0)], 1)                        # (G, S, n)
    prot = np.concatenate([modes > 0, np.repeat(bmask[None], G, 0)], 1).astype(np.int8)       # (G, S, n, nb)
    ref_prob = np.stack([predict(m, to_tensor(refs).to(dev)) for _, m in evs])
    n, R, S = len(picks), runs, len(scheme_names())
    prob = np.empty((len(evs), n, G, R, S, K), np.float32)
    cnt = np.empty((n, G, R, S, 3), np.int16)
    bout = np.empty((n, G, R, len(BCH_SCHEMES), 3), np.int32)
    jobs = [(j, ds, cfg["code"], int(picks[j]), x[j], modes[:, :, j], bmask[:, j], gammas, runs) for j in range(n)]
    with ProcessPoolExecutor(a.workers) as ex:
        for j, ims, c, bo in ex.map(job, jobs, chunksize=1):
            t = to_tensor(ims.reshape(-1, size, size)).to(dev)
            for e, (_, m) in enumerate(evs):
                prob[e, j] = predict(m, t).reshape(G, R, S, K)
            cnt[j], bout[j] = c, bo
            if j % 10 == 0 or j == n - 1:
                print(f"{ds}: {j + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)
    P2.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(P2.OUT / f"{ds}_val_part3{'_smoke' if a.smoke else ''}.npz", git_commit=git_commit(), dataset=ds,
                        classes=np.array(classes), evaluators=np.array([e[0] for e in evs]), picks=picks, y=y,
                        gammas=np.array(gammas), runs=runs, schemes=np.array(scheme_names()), B=B, modes=prot,
                        extra=extra, ref_prob=ref_prob, prob=prob, counts=cnt, bch_outcomes=bout,
                        sim_seconds=time.time() - t0)
    print(f"{ds}: done in {time.time() - t0:.0f} s")


def check(a):
    out = {}
    for ds in ("pneumoniamnist", "brisc3", "rsna"):
        d = np.load(P2.OUT / f"{ds}_val_part3.npz")
        o = np.load(P2.OUT / f"{ds}_val.npz")                 # Part 2 output (itself checked against the earlier runs)
        assert np.array_equal(d["picks"], o["picks"])
        sch, osch = [str(s) for s in d["schemes"]], [str(s) for s in o["schemes"]]
        res = {}
        for s in P2_KEEP:
            si, oi = sch.index(s), osch.index(s)
            res[s] = {"counts_equal": bool(np.array_equal(d["counts"][:, :, :, si], o["counts"][:, :, :, oi])),
                      "labels_equal_share": float((d["prob"][:, :, :, :, si].argmax(-1) == o["prob"][:, :, :, :, oi].argmax(-1)).mean()),
                      "max_prob_diff": float(np.abs(d["prob"][:, :, :, :, si] - o["prob"][:, :, :, :, oi]).max())}
            print(ds, s, res[s])
        out[ds] = res
    out["pass"] = all(v["counts_equal"] and v["labels_equal_share"] == 1.0 for r in out.values() if isinstance(r, dict)
                      for v in r.values())
    save_json(out, P2.RES / "part3_reproduction_check.json")
    print("reproduction check pass:", out["pass"])


def analyse(d):
    sch = [str(s) for s in d["schemes"]]
    gammas = [float(g) for g in d["gammas"]]
    y, B = d["y"], d["B"]
    K, n, R, nb = len(d["classes"]), len(d["y"]), int(d["runs"]), B.shape[1]
    st = S7.Stats(n, K)
    sumB = B.sum(1)
    res = {"dataset": str(d["dataset"]), "n_images": n, "runs": R, "gammas": gammas, "schemes": sch,
           "payload_bits_per_image_mean": float(sumB.mean()), "cost": {}, "blocks": {}, "bch_outcomes": {}, "evaluators": {}}
    for si, s in enumerate(sch):
        per = d["extra"][:, si] / sumB[None]
        res["cost"][s] = {"extra_per_payload_bit_mean": float(per.mean()), "min": float(per.min()), "max": float(per.max()),
                          "total_qubits_per_image_mean": float((sumB[None] + d["extra"][:, si]).mean()),
                          "protected_block_share": float((d["modes"][:, si] > 0).mean())}
    C = d["counts"].astype(np.float64)
    for gi, g in enumerate(gammas):
        for si, s in enumerate(sch):
            c = C[:, gi, :, si].sum(1) / (R * nb)
            res["blocks"][f"gamma={g}/{s}"] = {k: S7.ci(*st.wmean(c[:, t], np.ones(n, bool)))
                                               for t, k in enumerate(("intact", "concealed", "silent"))}
        for bi, (name, _k, _s) in enumerate(BCH_SCHEMES):
            o = d["bch_outcomes"][:, gi, :, bi].sum((0, 1))
            res["bch_outcomes"][f"gamma={g}/{name}"] = {"codewords": int(o[0]), "detected_failures": int(o[1]),
                                                       "miscorrections": int(o[2])}
    for e, ev in enumerate(d["evaluators"]):
        ref = d["ref_prob"][e].argmax(1)
        present = [c for c in range(K) if (ref == c).any()]
        Pe = d["prob"][e]
        E = {"run": str(ev), "name": P2.EV_NAME[e], "results": {}, "differences": {}}
        boots = {}
        for gi, g in enumerate(gammas):
            for si, s in enumerate(sch):
                agree = (Pe[:, gi, :, si].argmax(-1) == ref[:, None]).mean(1)
                pc = [st.wmean(agree, ref == c) for c in present]
                cb = (np.mean([v[0] for v in pc]), np.nanmean([v[1] for v in pc], 0))
                boots[f"gamma={g}/{s}"] = cb
                E["results"][f"gamma={g}/{s}"] = S7.ci(*cb)
        for g in gammas:
            def diff(a_, b_):
                A, Bb = boots[f"gamma={g}/{a_}"], boots[f"gamma={g}/{b_}"]
                E["differences"][f"gamma={g}/{a_} - {b_}"] = S7.ci(A[0] - Bb[0], A[1] - Bb[1])
            for src in ("gradcam", "fixedmap"):
                diff("bch131/uniform", f"rep3/{src}@1.0")                                    # Q4
                for other in ("variance", "shuffle"):
                    diff(f"bch131/{src}@eq163", f"bch131/{other}@eq163")                      # Q5 importance
            for src in ("gradcam", "fixedmap", "variance", "shuffle"):
                diff("bch163/uniform", f"bch131/{src}@eq163")                                 # Q5 uniform vs selective
        res["evaluators"][str(e)] = E
    return res


def summary(a):
    sfx = "_smoke" if a.smoke else ""
    res = {}
    for ds in a.datasets:
        p = P2.OUT / f"{ds}_val_part3{sfx}.npz"
        if p.exists():
            res[ds] = analyse(np.load(p))
    save_json({"meta": run_metadata(), "results": res}, P2.RES / f"part3{sfx}.json")
    L = ["# Part 3: uniform and selective BCH(255, k) codes — image level, validation images only\n",
         "Generated by `python scripts/classical_compare_part3.py summary`. Rules fixed before running "
         "(DECISIONS.md D70–D76). Class-balanced agreement [95% bootstrap CI over images, 2000 resamples, seed 12345, "
         "paired]. Cost = extra qubits per payload bit. Main pipeline (syntax-only detection, edge interpolation). "
         "BCH: systematic, payload of protected blocks packed as one stream (last codeword shortened), bounded-distance "
         "decoding; above t the received information bits are kept (detected failure) or the decoder's wrong bits pass "
         "(miscorrection). No test set.\n"]
    L += P2.tables(res, None)
    L += ["## BCH decoder outcomes (all images and runs; codewords with more than t flips)\n",
          "| Dataset | Scheme | " + " | ".join(f"γ={g:g}" for g in next(iter(res.values()))["gammas"]) + " |", "|---|---|" + "---|" * len(next(iter(res.values()))["gammas"])]
    for ds, r in res.items():
        for name, _k, _s in BCH_SCHEMES:
            cells = []
            for g in r["gammas"]:
                o = r["bch_outcomes"][f"gamma={g}/{name}"]
                cells.append(f"{o['detected_failures']} + {o['miscorrections']} of {o['codewords']:,}")
            L.append(f"| {ds} | {name} | " + " | ".join(cells) + " |")
    L.append("\nCell = detected failures + miscorrections of all codewords sent.\n")
    (P2.RES / f"part3{sfx}.md").write_text("\n".join(L) + "\n")
    print(f"wrote {P2.RES / f'part3{sfx}.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["simulate", "check", "summary"])
    ap.add_argument("--dataset", choices=list(P2.N_PER_CLASS))
    ap.add_argument("--datasets", nargs="+", default=list(P2.N_PER_CLASS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"simulate": simulate, "check": check, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
