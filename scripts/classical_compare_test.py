"""Test-set confirmation run of the classical comparison (Parts 2 and 3 on the full test sets).
Plan fixed before any test image was read: results/classical_compare/TEST_PLAN.md, DECISIONS.md D77-D87.

Channel draws are the full-run draws default_rng([2030, dataset code, split, index, round(10000 gamma), run]) (D78);
classical streams as in Parts 2-3 (D79); masks by the Parts 2-3 rules (D80). Reuses scripts/full_run.py,
scripts/classical_compare_part2.py and scripts/classical_compare_part3.py unchanged.

Usage:
  python scripts/classical_compare_test.py simulate --dataset brisc3 --split val     # dry run, 5 validation images (D86)
  python scripts/classical_compare_test.py check --split val
  python scripts/classical_compare_test.py summary --split val
  python scripts/classical_compare_test.py simulate --dataset rsna --split test --batch-size 100   # Step 3 only
  python scripts/classical_compare_test.py check --split test                                     # before reading results
  python scripts/classical_compare_test.py summary --split test
"""
import argparse
import hashlib
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from qmit import jpegblocks as jb
from qmit import qldpc as q
from qmit import transmit as tx
from qmit.data.datasets import to_tensor
from qmit.evaluate import load_run
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, ROOT, get_device, git_commit, run_metadata, save_json

_sp = importlib.util.spec_from_file_location("p3", ROOT / "scripts" / "classical_compare_part3.py")
P3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(P3)
P2, FR, S7 = P3.P2, P3.FR, P3.S7

DATASETS = ["pneumoniamnist", "brisc3", "rsna"]
GAMMAS, RUNS, G_PRIMARY = FR.GAMMAS, 20, 0.12
OUT, RES = P2.OUT, P2.RES
FIG = ROOT / "figures"
MAJ = 11                                                       # majority outcome: >= 11 of 20 runs agree

QSETS = [("main", "none"), ("main", "full"), ("main", "gradcam/weight@0.25"), ("main", "fixedmap/weight@0.25"),
         ("main", "variance/weight@0.25"), ("main", "shuffle@0.25")]
STORED = {"none": "main|none", "full": "main|full", "quantum/gradcam@0.25": "main|gradcam/weight@0.25",
          "quantum/fixedmap@0.25": "main|fixedmap/weight@0.25", "quantum/variance@0.25": "main|variance/weight@0.25",
          "quantum/shuffle@0.25": "main|shuffle@0.25"}
REP_SCHEMES = ["rep3/uniform", "rep5/uniform"] + [f"rep3/{s}@1.0" for s in ("gradcam", "fixedmap", "variance", "shuffle")] \
              + [f"rep5/{s}@2.0" for s in ("gradcam", "fixedmap")]
MODE_SCHEMES = list(STORED) + REP_SCHEMES                       # 14, delivered by P2.deliver_modes
BCH_NAMES = [s[0] for s in P3.BCH_SCHEMES]                      # 7, delivered by P3.deliver_bch
SCHEMES = MODE_SCHEMES + BCH_NAMES                              # storage order (21)
TABLE_ORDER = ["none", "full", "quantum/gradcam@0.25", "quantum/fixedmap@0.25", "quantum/variance@0.25",
               "quantum/shuffle@0.25", "rep3/uniform", "rep5/uniform", "bch163/uniform", "bch131/uniform",
               "bch115/uniform"] + [f"bch131/{s}@eq163" for s in ("gradcam", "fixedmap", "variance", "shuffle")] \
              + [f"rep3/{s}@1.0" for s in ("gradcam", "fixedmap", "variance", "shuffle")] \
              + [f"rep5/{s}@2.0" for s in ("gradcam", "fixedmap")]
assert sorted(TABLE_ORDER) == sorted(SCHEMES) and len(SCHEMES) == 21
SRC_NAME = {"gradcam": "Grad-CAM", "fixedmap": "fixed map", "variance": "variance", "shuffle": "shuffle"}


def display(s):
    """Names of TEST_PLAN.md 1a."""
    fixed = {"none": "No protection", "full": "Uniform quantum", "rep3/uniform": "Uniform rep-3",
             "rep5/uniform": "Uniform rep-5", "bch163/uniform": "Uniform BCH(255,163)",
             "bch131/uniform": "Uniform BCH(255,131)", "bch115/uniform": "Uniform BCH(255,115)"}
    if s in fixed:
        return fixed[s]
    fam, rest = s.split("/")
    src = SRC_NAME[rest.split("@")[0]]
    return {"quantum": f"Selective quantum, {src}", "bch131": f"Selective BCH(255,131), {src}",
            "rep3": f"Selective rep-3, {src}", "rep5": f"Selective rep-5, {src}"}[fam]


H = {"H1": ("bch131/uniform", "quantum/gradcam@0.25"), "H2": ("bch131/uniform", "full")}
S1 = [("bch163/uniform", f"bch131/{s}@eq163") for s in ("gradcam", "fixedmap", "variance", "shuffle")] + \
     [("bch131/uniform", f"rep3/{s}@1.0") for s in ("gradcam", "fixedmap", "variance", "shuffle")] + \
     [("rep3/uniform", f"rep5/{s}@2.0") for s in ("gradcam", "fixedmap")]
S2 = [(f"{fam}/{a}@{lv}", f"{fam}/{b}@{lv}") for fam, lv in (("bch131", "eq163"), ("rep3", "1.0"))
      for a in ("gradcam", "fixedmap") for b in ("variance", "shuffle")]
S3 = [("bch163/uniform", "rep3/uniform"), ("rep3/uniform", "quantum/gradcam@0.25"), ("rep3/uniform", "quantum/fixedmap@0.25")]
DIFFS = {"H1": [H["H1"]], "H2": [H["H2"]], "S1": S1, "S2": S2, "S3": S3}


def channel_rng(code, split_code, idx, g, r):
    return np.random.default_rng([FR.CHANNEL_SEED, code, split_code, int(idx), round(10000 * g), r])


# ---------------------------------------------------------------- simulation

_POOLS = {}


def job(args):
    j, code, split_code, idx, img, modes, bmask, gammas, runs = args
    enc = jb.parse(jb.encode(img))
    h = img.shape[0]
    G, Sm, Sb = len(gammas), modes.shape[1], bmask.shape[0]
    ims = np.empty((G, runs, Sm + Sb, h, h), np.uint8)
    cnt = np.zeros((G, runs, Sm + Sb, 3), np.int16)
    bout = np.zeros((G, runs, Sb, 3), np.int32)
    n_par = -(-sum(len(b) for b in enc.block_bits) // 115) + 1
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool, pu = _POOLS[g], q.p_unprotected(g)
        for r in range(runs):
            draw = tx.draw_channel(enc, pu, len(pool), channel_rng(code, split_code, idx, g, r))
            erng = np.random.default_rng([P2.REP_SEED, code, int(idx), round(10000 * g), r])
            ex = [(erng.random((4, len(b))) < pu).astype(np.uint8) for b in enc.block_bits]
            upar = np.random.default_rng([P3.PARITY_SEED, code, int(idx), round(10000 * g), r]).random((n_par, 140))
            for si in range(Sm):
                im, ok, pdam = P2.deliver_modes(enc, modes[gi, si], draw, ex, pool)
                ims[gi, r, si] = im
                cnt[gi, r, si] = [(ok & ~pdam).sum(), (~ok).sum(), (ok & pdam).sum()]
            for bi, (_n, k, _s) in enumerate(P3.BCH_SCHEMES):
                im, ok, pdam, o = P3.deliver_bch(enc, bmask[bi], k, draw, upar, pu)
                ims[gi, r, Sm + bi] = im
                cnt[gi, r, Sm + bi] = [(ok & ~pdam).sum(), (~ok).sum(), (ok & pdam).sum()]
                bout[gi, r, bi] = o
    return j, ims, cnt, bout


def build_masks(B, W, U, gammas):
    """modes (G, 14, n, nb) in {0,1,3,5}; bch mask (7, n, nb); extra qubits (G, 21, n)."""
    n, nb = B.shape
    qm = FR.compute_masks(B, W, U, FR.pl_values(), gammas, QSETS)              # (G, 6, n, nb)
    p2modes, p2extra = P2.build_modes(B, W, U, gammas)                          # Part 2 rule, all its schemes
    p2n = [s[0] for s in P2.schemes()]
    G = len(gammas)
    modes = np.zeros((G, len(MODE_SCHEMES), n, nb), np.int8)
    extra = np.zeros((G, len(SCHEMES), n))
    cq = FR.qubit_cost(B)
    for si, s in enumerate(MODE_SCHEMES):
        if s in STORED:
            m = qm[:, QSETS.index(("main", STORED[s][5:]))]
            modes[:, si] = m.astype(np.int8)
            extra[:, si] = (m * cq[None]).sum(-1)
        else:
            modes[:, si] = p2modes[:, p2n.index(s)]
            extra[:, si] = p2extra[:, p2n.index(s)]
    for s in ("full", "quantum/gradcam@0.25", "quantum/fixedmap@0.25"):          # same masks by two routes
        assert np.array_equal(modes[:, MODE_SCHEMES.index(s)], p2modes[:, p2n.index(s)])
    bmask, bextra = P3.bch_masks(B, W, U)
    extra[:, len(MODE_SCHEMES):] = bextra[None]
    return modes, bmask, extra, qm


def sample(ds, cfg, data, split):
    xs, ys = data["folds"][split]
    if split == "test":
        picks = np.arange(len(ys))
        return picks, np.arange(len(picks))
    rng = np.random.default_rng(FR.PICK_SEED)                                   # Part 2 validation sample
    if cfg.get("views"):
        sel = (data["index"].fold == "val").to_numpy()
        views = data["arrays"]["view"][sel]
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero((views == v) & (ys == c)), P2.N_PER_CLASS[ds], replace=False)
                                        for v in ("AP", "PA") for c in range(len(data["classes"]))]))
    else:
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero(ys == c), P2.N_PER_CLASS[ds], replace=False)
                                        for c in range(len(data["classes"]))]))
    n = len(picks)
    return picks, np.array([0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5])   # D86: 5 images simulated


def simulate(a):
    ds, cfg, split = a.dataset, FR.DS[a.dataset], a.split
    t0 = time.time()
    dev = get_device()
    sender, scfg, data, sep = load_run(cfg["sender"], "best", dev)
    evs = [(run, *load_run(run, "best", dev)[:1]) for run in cfg["evaluators"]]
    classes = data["classes"]
    K, size, g8 = len(classes), cfg["size"], cfg["size"] // 8
    xs, ys = data["folds"][split]
    picks, sim = sample(ds, cfg, data, split)
    x, y = xs[picks], ys[picks]
    sel = (data["index"].fold == split).to_numpy() if cfg.get("views") else None
    views = data["arrays"]["view"][sel][picks] if cfg.get("views") else np.array([])
    encs = [jb.parse(jb.encode(im)) for im in x]
    refs = np.stack([jb.decode_image(e)[0] for e in encs])
    B = np.array([e.B for e in encs])
    fixed = np.load(OUTPUTS / "importance" / f"{ds}_fixed_map_train.npy")
    _, cam, _, _ = gradcam_batched(sender, "sender", to_tensor(refs).to(dev), out_size=size)
    W = {"gradcam": block_weights(normalise_max(cam.numpy())), "variance": block_weights(variance_map(refs)),
         "fixedmap": np.repeat(fixed[None], len(picks), 0)}
    U = np.random.default_rng(FR.RANDOM_SEED).random((len(picks), g8, g8))
    gammas, runs = GAMMAS, RUNS
    modes, bmask, extra, qm = build_masks(B, W, U, gammas)
    print(f"{ds} {split}: masks built ({time.time() - t0:.0f} s)", flush=True)

    # D80: inputs equal the stored ones (no result is read here)
    stored = OUTPUTS / "full" / f"{ds}_{split}.npz"
    input_check = {}
    if stored.exists():
        o = np.load(stored)
        if np.array_equal(o["picks"], picks):
            osets = [str(s) for s in o["settings"]]
            om = np.unpackbits(o["masks_packed"], axis=-1)[..., :B.shape[1]].astype(bool)
            input_check = {"weights_gradcam": float(np.abs(o["weights_gradcam"] - W["gradcam"]).max()),
                           "weights_variance": float(np.abs(o["weights_variance"] - W["variance"]).max()),
                           "fixed_map": float(np.abs(o["weights_fixedmap"] - fixed).max()),
                           "random_u": float(np.abs(o["random_u"] - U).max()), "B_equal": bool(np.array_equal(o["B"], B)),
                           "quantum_masks_equal": {f"{p}|{s}": bool(np.array_equal(om[:, osets.index(f"{p}|{s}")], qm[:, i]))
                                                   for i, (p, s) in enumerate(QSETS)}}
            print("input check vs stored:", input_check, flush=True)
            assert input_check["B_equal"] and all(input_check["quantum_masks_equal"].values())
            assert max(input_check[k] for k in ("weights_gradcam", "weights_variance", "fixed_map", "random_u")) == 0.0
    elif split == "test":
        raise SystemExit(f"{stored} missing: the stored test outputs are required (D78)")
    for part in ("", "_part3"):                                     # val: masks equal Parts 2-3 (inputs, not results)
        p = OUT / f"{ds}_val{part}.npz"
        if split == "val" and p.exists():
            o = np.load(p)
            assert np.array_equal(o["picks"], picks)
            osch = [str(s) for s in o["schemes"]]
            for si, s in enumerate(MODE_SCHEMES):
                if s in osch:
                    om = o["modes"][:, osch.index(s)]
                    mine = modes[:, si] if not part else (modes[:, si] > 0).astype(np.int8)
                    assert np.array_equal(om, mine), (p.name, s)
            for bi, s in enumerate(BCH_NAMES):
                if s in osch:
                    assert np.array_equal(o["modes"][:, osch.index(s)], np.repeat(bmask[bi][None], len(gammas), 0).astype(np.int8)), s
            input_check[f"masks_equal_{p.name}"] = True

    ref_prob = np.stack([predict(m, to_tensor(refs).to(dev)) for _, m in evs])
    sender_prob = predict(sender, to_tensor(refs).to(dev))
    n, G, R, S = len(sim), len(gammas), runs, len(SCHEMES)
    prob = np.empty((len(evs), n, G, R, S, K), np.float32)
    cnt = np.empty((n, G, R, S, 3), np.int16)
    bout = np.empty((n, G, R, len(BCH_NAMES), 3), np.int32)
    split_code = 0 if split == "val" else 1
    tag = f"{ds}_{split}_cc"
    bs = a.batch_size or n
    parts = OUT / "parts" / tag
    fp = hashlib.sha256(np.packbits(modes > 0).tobytes() + modes.tobytes() + np.packbits(bmask).tobytes() + picks.tobytes()
                        + sim.tobytes() + "|".join(SCHEMES).encode() + np.array(gammas).tobytes() + str(runs).encode()).hexdigest()[:16]
    new_batches = 0
    for b0 in range(0, n, bs):
        idx = np.arange(b0, min(n, b0 + bs))
        part = parts / f"batch_{b0:05d}.npz"
        if a.batch_size and part.exists():
            z = np.load(part)
            assert str(z["fingerprint"]) == fp and np.array_equal(z["images"], idx), f"{part} is from another configuration"
            prob[:, idx], cnt[idx], bout[idx] = z["prob"], z["counts"], z["bch_outcomes"]
            print(f"batch {b0}: loaded from {part.name}", flush=True)
            continue
        if a.stop_after_batches and new_batches >= a.stop_after_batches:
            print(f"stopping after {new_batches} new batches (testing)", flush=True)
            return
        jobs = [(j, cfg["code"], split_code, int(picks[sim[j]]), x[sim[j]], modes[:, :, sim[j]], bmask[:, sim[j]], gammas, runs)
                for j in idx]
        with ProcessPoolExecutor(a.workers) as ex:
            for j, ims, c, bo in ex.map(job, jobs, chunksize=1):
                t = to_tensor(ims.reshape(-1, size, size)).to(dev)
                for e, (_, m) in enumerate(evs):
                    prob[e, j] = predict(m, t).reshape(G, R, S, K)
                cnt[j], bout[j] = c, bo
                if j % 10 == 0 or j == n - 1:
                    print(f"{ds} {split}: {j + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)
        if a.batch_size:
            parts.mkdir(parents=True, exist_ok=True)
            tmp = parts / f"batch_{b0:05d}.tmp.npz"
            np.savez(tmp, fingerprint=fp, images=idx, prob=prob[:, idx], counts=cnt[idx], bch_outcomes=bout[idx])
            tmp.rename(part)
            new_batches += 1
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{tag}.npz", git_commit=git_commit(), dataset=ds, split=split, classes=np.array(classes),
        sender=cfg["sender"], evaluators=np.array([e[0] for e in evs]), picks=picks[sim], sample_picks=picks,
        sim_positions=sim, y=y[sim], views=views[sim] if len(views) else views, gammas=np.array(gammas), runs=runs,
        schemes=np.array(SCHEMES), B=B[sim], modes=modes[:, :, sim], bch_mask=bmask[:, sim], extra=extra[:, :, sim],
        ref_prob=ref_prob[:, sim], sender_prob=sender_prob[sim], prob=prob, counts=cnt, bch_outcomes=bout,
        input_check=json.dumps(input_check), config_fingerprint=fp, batch_size=a.batch_size, sim_seconds=time.time() - t0)
    print(f"{ds} {split}: done in {time.time() - t0:.0f} s ({(time.time() - t0) / n:.1f} s per image incl. setup)")


# ---------------------------------------------------------------- reproduction check (D85, D86)


def _cmp(new, si, old_counts, old_prob, oi, sel=slice(None)):
    return {"counts_equal": bool(np.array_equal(new["counts"][:, :, :, si], old_counts[sel][:, :, :, oi, :3])),
            "labels_equal_share": float((new["prob"][:, :, :, :, si].argmax(-1) == old_prob[:, sel][:, :, :, :, oi].argmax(-1)).mean()),
            "max_prob_diff": float(np.abs(new["prob"][:, :, :, :, si] - old_prob[:, sel][:, :, :, :, oi]).max())}


def check(a):
    out = {}
    sch = SCHEMES
    for ds in a.datasets:
        p = OUT / f"{ds}_{a.split}_cc.npz"
        if not p.exists():
            out[ds] = "missing"
            continue
        d = np.load(p)
        res = {}
        st = OUTPUTS / "full" / f"{ds}_{a.split}.npz"
        if st.exists() and np.array_equal(np.load(st)["picks"], d["sample_picks"]):
            o = np.load(st)
            osets = [str(s) for s in o["settings"]]
            pos = d["sim_positions"]
            for s, old in STORED.items():
                res[f"{s} vs {st.name}"] = _cmp(d, sch.index(s), o["counts"], o["prob"], osets.index(old), pos)
        if a.split == "val":
            for part in ("", "_part3"):
                pp = OUT / f"{ds}_val{part}.npz"
                if ds == "pneumoniamnist" or not pp.exists():
                    continue                                          # Part 2 PneumoniaMNIST draws used seed 2029
                o = np.load(pp)
                osch = [str(s) for s in o["schemes"]]
                pos = d["sim_positions"]
                for s in sch:
                    if s in osch:
                        res[f"{s} vs {pp.name}"] = {
                            "counts_equal": bool(np.array_equal(d["counts"][:, :, :, sch.index(s)], o["counts"][pos][:, :, :, osch.index(s)])),
                            "labels_equal_share": float((d["prob"][:, :, :, :, sch.index(s)].argmax(-1) == o["prob"][:, pos][:, :, :, :, osch.index(s)].argmax(-1)).mean()),
                            "max_prob_diff": float(np.abs(d["prob"][:, :, :, :, sch.index(s)] - o["prob"][:, pos][:, :, :, :, osch.index(s)]).max())}
                if part == "_part3":
                    bi = [BCH_NAMES.index(s) for s in BCH_NAMES]
                    res[f"bch_outcomes vs {pp.name}"] = {"equal": bool(np.array_equal(d["bch_outcomes"], o["bch_outcomes"][pos][:, :, :, bi]))}
        out[ds] = res
        for k, v in res.items():
            print(ds, k, v)
    flat = [v for r in out.values() if isinstance(r, dict) for v in r.values()]
    out["n_comparisons"] = len(flat)
    out["pass"] = bool(flat) and all(v.get("equal", True) and v.get("counts_equal", True) and v.get("max_prob_diff", 0.0) == 0.0
                                     for v in flat) and all(isinstance(out[ds], dict) for ds in a.datasets)
    if a.split == "test":
        out["pass"] = out["pass"] and all(sum(k.endswith("_test.npz") for k in out[ds]) == 6 for ds in a.datasets)
    target = RES / ("test_reproduction_check.json" if a.split == "test" else "dryrun/dryrun_reproduction_check.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, target)
    print("reproduction check pass:", out["pass"], f"({out['n_comparisons']} comparisons) ->", target)


# ---------------------------------------------------------------- analysis


def cp_upper(x, n, conf=0.95):
    from scipy.stats import beta
    return 1.0 if x >= n else float(beta.ppf(conf, x + 1, n - x))


def mcnemar(a_, b_):
    from scipy.stats import binomtest
    x1, x2 = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
    return {"first_only": x1, "second_only": x2,
            "p_exact": float(binomtest(min(x1, x2), x1 + x2, 0.5).pvalue) if x1 + x2 else 1.0}


def agreement_block(Pe, ref, K, rows, gammas):
    """Class-balanced agreement, paired differences, McNemar and 1e items over the image subset `rows`."""
    n = len(rows)
    st = S7.Stats(n, K)
    r_ = ref[rows]
    present = [c for c in range(K) if (r_ == c).any()]
    res, boots, major = {}, {}, {}
    perfect = {}
    for gi, g in enumerate(gammas):
        for s in SCHEMES:
            lab = Pe[rows][:, gi, :, SCHEMES.index(s)].argmax(-1)              # (n, R)
            ag_runs = lab == r_[:, None]
            agree = ag_runs.mean(1)
            pc = [st.wmean(agree, r_ == c) for c in present]
            cb = (np.mean([v[0] for v in pc]), np.nanmean([v[1] for v in pc], 0))
            key = f"gamma={g}/{s}"
            boots[key] = cb
            res[key] = S7.ci(*cb)
            major[key] = ag_runs.sum(1) >= MAJ
            x = int((~major[key]).sum())
            perfect[key] = {"images_majority_changed": x, "image_runs_changed": int((~ag_runs).sum()),
                            "image_runs": int(ag_runs.size), "images": n, "cp_upper95_share_majority_changed": cp_upper(x, n)}
    diffs, mc = {}, {}
    for g in gammas:
        for grp, pairs in DIFFS.items():
            for a_, b_ in pairs:
                A, Bb = boots[f"gamma={g}/{a_}"], boots[f"gamma={g}/{b_}"]
                diffs[f"gamma={g}/{a_} - {b_}"] = S7.ci(A[0] - Bb[0], A[1] - Bb[1])
        for h in ("H1", "H2"):
            a_, b_ = H[h]
            mc[f"gamma={g}/{h}"] = mcnemar(major[f"gamma={g}/{a_}"], major[f"gamma={g}/{b_}"])
    return {"n_images": n, "reference_classes_present": present, "results": res, "differences": diffs, "mcnemar": mc,
            "perfect": perfect}


def classifier_perf(prob, y, K):
    """Accuracy, AUC, sensitivity, specificity vs ground truth on the reference images (D87)."""
    n = len(y)
    st = S7.Stats(n, K)
    pred = prob.argmax(1)
    allm = np.ones(n, bool)
    out = {"accuracy": S7.ci(*st.wmean((pred == y).astype(float), allm)), "auc": S7.ci(*st.auc(prob[None], y))}
    if K == 2:
        out["sensitivity"] = S7.ci(*st.wmean((pred == 1).astype(float), y == 1))
        out["specificity"] = S7.ci(*st.wmean((pred == 0).astype(float), y == 0))
    else:
        se = [st.wmean((pred == c).astype(float), y == c) for c in range(K)]
        sp = [st.wmean((pred != c).astype(float), y != c) for c in range(K)]
        out["sensitivity"] = S7.ci(np.mean([v[0] for v in se]), np.mean([v[1] for v in se], 0))
        out["specificity"] = S7.ci(np.mean([v[0] for v in sp]), np.mean([v[1] for v in sp], 0))
    return out


def load_for_summary(ds, split):
    d = dict(np.load(OUT / f"{ds}_{split}_cc.npz"))
    if split == "test":                                              # D78: six schemes from the stored outputs
        o = np.load(OUTPUTS / "full" / f"{ds}_test.npz")
        assert np.array_equal(o["picks"], d["picks"])
        osets = [str(s) for s in o["settings"]]
        for s, old in STORED.items():
            si, oi = SCHEMES.index(s), osets.index(old)
            d["prob"][:, :, :, :, si] = o["prob"][:, :, :, :, oi]
            d["counts"][:, :, :, si] = o["counts"][:, :, :, oi, :3]
    return d


def analyse(d):
    gammas = [float(g) for g in d["gammas"]]
    y, B = d["y"], d["B"]
    K, n, R, nb = len(d["classes"]), len(y), int(d["runs"]), B.shape[1]
    sumB = B.sum(1)
    res = {"dataset": str(d["dataset"]), "split": str(d["split"]), "n_images": n, "runs": R, "gammas": gammas,
           "classes": [str(c) for c in d["classes"]], "payload_bits_per_image_mean": float(sumB.mean()),
           "cost": {}, "blocks": {}, "bch_outcomes": {}, "evaluators": {}, "classifiers": {}}
    for si, s in enumerate(SCHEMES):
        per = d["extra"][:, si] / sumB[None]
        res["cost"][s] = {"extra_per_payload_bit_mean": float(per.mean()), "min": float(per.min()), "max": float(per.max()),
                          "total_qubits_per_image_mean": float((sumB[None] + d["extra"][:, si]).mean())}
    C = d["counts"].astype(np.float64)
    for gi, g in enumerate(gammas):
        for si, s in enumerate(SCHEMES):
            c = C[:, gi, :, si].sum((0, 1)) / (n * R * nb)
            res["blocks"][f"gamma={g}/{s}"] = dict(zip(("intact", "concealed", "silent"), map(float, c)))
        for bi, name in enumerate(BCH_NAMES):
            o = d["bch_outcomes"][:, gi, :, bi].sum((0, 1))
            res["bch_outcomes"][f"gamma={g}/{name}"] = {"codewords": int(o[0]), "detected_failures": int(o[1]),
                                                       "miscorrections": int(o[2])}
    views = d["views"]
    for e, ev in enumerate(d["evaluators"]):
        ref = d["ref_prob"][e].argmax(1)
        E = {"run": str(ev), "name": P2.EV_NAME[e], "all": agreement_block(d["prob"][e], ref, K, np.arange(n), gammas)}
        if len(views):
            for v in ("AP", "PA"):
                E[v] = agreement_block(d["prob"][e], ref, K, np.flatnonzero(views == v), gammas)
        res["evaluators"][str(e)] = E
    res["classifiers"]["sender: " + str(d["sender"])] = classifier_perf(d["sender_prob"], y, K)
    for e, ev in enumerate(d["evaluators"]):
        res["classifiers"][f"evaluator {e}: {ev}"] = classifier_perf(d["ref_prob"][e], y, K)
    res["ground_truth_counts"] = {str(c): int((y == i).sum()) for i, c in enumerate(d["classes"])}
    if len(views):
        res["views"] = {v: int((views == v).sum()) for v in ("AP", "PA")}
    return res


def f3(e):
    return f"{e['value']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"


def fd(e):
    return f"{e['value']:+.3f} [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}]"


def h_support(h, e):
    return e["ci95_low"] > 0 if h == "H1" else e["ci95_low"] > -0.01


def report(res, split):
    gp = G_PRIMARY
    dry = split != "test"
    L = [("# DRY RUN (5 validation images per dataset): pipeline check only, NOT results\n" if dry else
          "# Test-set confirmation run: quantum code vs classical codes\n"),
         f"Generated by `python scripts/classical_compare_test.py summary --split {split}`. Plan fixed before any test "
         "image was read: `results/classical_compare/TEST_PLAN.md`, DECISIONS.md D77–D87. Class-balanced agreement against "
         "each evaluator's label on the error-free JPEG-75 image; value of an image = mean over its 20 runs; 95% paired "
         "bootstrap CI over images (2000 resamples, seed 12345, percentile). Cost = extra qubits per payload bit. Main "
         "pipeline (syntax-only detection, edge interpolation), λ = 0.\n"]
    if dry:
        L.append("These numbers come from 5 images per dataset and say nothing about the schemes.\n")
    # primary
    L += ["## Primary analysis (γ = 0.12, DenseNet-121)\n",
          "| Dataset | n | H1: BCH(255,131) − selective quantum Grad-CAM@0.25 | supported (CI > 0) | "
          "H2: BCH(255,131) − uniform quantum | supported (lower > −0.01) |", "|---|---|---|---|---|---|"]
    allok = True
    for ds, r in res.items():
        E = r["evaluators"]["0"]["all"]
        cells = []
        for h in ("H1", "H2"):
            a_, b_ = H[h]
            e = E["differences"][f"gamma={gp}/{a_} - {b_}"]
            ok = h_support(h, e)
            allok &= ok
            cells += [fd(e), "yes" if ok else "**no**"]
        L.append(f"| {ds} | {r['n_images']} | " + " | ".join(cells) + " |")
    L += ["", f"**Main claim: {'CONFIRMED' if allok and len(res) == 3 else 'NOT CONFIRMED'}** "
          f"(rule: H1 and H2 hold on all three datasets{'; dry run, not a verdict' if dry else ''}).\n"]
    # secondary S1-S3 at primary point, both evaluators
    labels = {"S1": "S1. Uniform comparator − selective scheme (fails 'no selective scheme clearly better' if CI entirely below 0)",
              "S2": "S2. Importance map − baseline", "S3": "S3. Uniform-scheme comparisons"}
    for grp in ("S1", "S2", "S3"):
        L += [f"## {labels[grp]} — secondary, γ = 0.12\n", "| Dataset | Comparison | DenseNet-121 | EfficientNet-B0 |", "|---|---|---|---|"]
        for ds, r in res.items():
            for a_, b_ in DIFFS[grp]:
                cells = []
                for e in ("0", "1"):
                    v = r["evaluators"][e]["all"]["differences"][f"gamma={gp}/{a_} - {b_}"]
                    flag = (" (below 0: fails)" if grp == "S1" and v["ci95_high"] < 0 else
                            " *" if v["ci95_low"] > 0 or v["ci95_high"] < 0 else "")
                    cells.append(fd(v) + flag)
                L.append(f"| {ds} | {display(a_)} − {display(b_)} | " + " | ".join(cells) + " |")
        L.append("\n* = CI excludes 0.\n")
    # S4: all gammas
    L.append("## S4. H1, H2, S1–S3 at all gammas, both evaluators (secondary)\n")
    for ds, r in res.items():
        for e in ("0", "1"):
            E = r["evaluators"][e]["all"]
            L += [f"### {ds}, {r['evaluators'][e]['name']}\n", "| Comparison | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |",
                  "|---|" + "---|" * len(r["gammas"])]
            for grp, pairs in DIFFS.items():
                for a_, b_ in pairs:
                    L.append(f"| {grp}: {display(a_)} − {display(b_)} | " + " | ".join(
                        fd(E["differences"][f"gamma={g}/{a_} - {b_}"]) for g in r["gammas"]) + " |")
            L.append("")
    # S5 views
    for ds, r in res.items():
        if "views" not in r:
            continue
        L.append(f"## S5. {ds} by view (secondary)\n")
        for v in ("AP", "PA"):
            for e in ("0", "1"):
                E = r["evaluators"][e][v]
                L += [f"### {v} ({E['n_images']} images), {r['evaluators'][e]['name']}, γ = 0.12\n",
                      "| Scheme | Class-balanced agreement |", "|---|---|"]
                L += [f"| {display(s)} | {f3(E['results'][f'gamma={gp}/{s}'])} |" for s in TABLE_ORDER]
                L += ["", "| Comparison | Difference |", "|---|---|"]
                for grp, pairs in DIFFS.items():
                    for a_, b_ in pairs:
                        L.append(f"| {grp}: {display(a_)} − {display(b_)} | {fd(E['differences'][f'gamma={gp}/{a_} - {b_}'])} |")
                L.append("")
            L.append(f"All gammas for {v}: `test.json`, evaluators → {v}.\n")
    # S6
    L += ["## S6. McNemar exact test, H1 and H2 (secondary; one outcome per image: ≥ 11 of 20 runs agree)\n",
          "| Dataset | Evaluator | Test | " + " | ".join(f"γ={g:g}" for g in GAMMAS) + " |", "|---|---|---|" + "---|" * len(GAMMAS)]
    for ds, r in res.items():
        for e in ("0", "1"):
            for h in ("H1", "H2"):
                L.append(f"| {ds} | {r['evaluators'][e]['name']} | {h} | " + " | ".join(
                    "{first_only}/{second_only}, p={p_exact:.2g}".format(**r["evaluators"][e]["all"]["mcnemar"][f"gamma={g}/{h}"])
                    for g in r["gammas"]) + " |")
    L.append("\nCell = images agreeing only under the first scheme / only under the second, exact two-sided p.\n")
    # per dataset tables
    for ds, r in res.items():
        L += [f"## {ds}: {r['n_images']} images, {r['runs']} runs, mean payload {r['payload_bits_per_image_mean']:.0f} bits per image\n",
              "### Cost\n", "| Scheme | Extra qubits per payload bit, mean (range) | Total qubits per image, mean |", "|---|---|---|"]
        for s in TABLE_ORDER:
            c = r["cost"][s]
            L.append(f"| {display(s)} | {c['extra_per_payload_bit_mean']:.2f} ({c['min']:.2f}–{c['max']:.2f}) | {c['total_qubits_per_image_mean']:,.0f} |")
        L.append("")
        for e in ("0", "1"):
            E = r["evaluators"][e]["all"]
            L += [f"### Class-balanced agreement, {r['evaluators'][e]['name']}\n",
                  "| Scheme | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " | γ=0.12 with 95% CI |", "|---|" + "---|" * (len(r["gammas"]) + 1)]
            for s in TABLE_ORDER:
                L.append(f"| {display(s)} | " + " | ".join(f"{E['results'][f'gamma={g}/{s}']['value']:.3f}" for g in r["gammas"])
                         + f" | {f3(E['results'][f'gamma={gp}/{s}'])} |")
            L += ["", f"### Perfect-score check (1e), {r['evaluators'][e]['name']}\n",
                  "Cell = images with changed majority label / image-runs with changed label; one-sided 95% Clopper–Pearson "
                  f"upper bound on the share of images with a changed majority label (n = {r['n_images']}).\n",
                  "| Scheme | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |", "|---|" + "---|" * len(r["gammas"])]
            for s in TABLE_ORDER:
                L.append(f"| {display(s)} | " + " | ".join(
                    "{images_majority_changed} / {image_runs_changed} (≤{cp_upper95_share_majority_changed:.4f})".format(
                        **E["perfect"][f"gamma={g}/{s}"]) for g in r["gammas"]) + " |")
            L.append("")
        L += ["### Block fates (share of blocks intact / concealed / silent, over all images and runs)\n",
              "| Scheme | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |", "|---|" + "---|" * len(r["gammas"])]
        for s in TABLE_ORDER:
            L.append(f"| {display(s)} | " + " | ".join("{intact:.3f} / {concealed:.3f} / {silent:.3f}".format(
                **r["blocks"][f"gamma={g}/{s}"]) for g in r["gammas"]) + " |")
        L += ["", "### BCH decoder outcomes (detected failures + miscorrections of all codewords sent)\n",
              "| Scheme | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |", "|---|" + "---|" * len(r["gammas"])]
        for name in BCH_NAMES:
            L.append(f"| {display(name)} | " + " | ".join("{detected_failures} + {miscorrections} of {codewords:,}".format(
                **r["bch_outcomes"][f"gamma={g}/{name}"]) for g in r["gammas"]) + " |")
        L += ["", f"### Classifiers on the reference {'test' if not dry else 'dry-run'} images (JPEG-75 through the project codec, no noise)\n",
              f"Ground truth: {r['ground_truth_counts']}" + (f"; views {r['views']}" if "views" in r else "") + ". "
              + ("Positive class = " + r["classes"][1] + "." if len(r["classes"]) == 2 else
                 "AUC = macro one-vs-rest; sensitivity and specificity = macro means of the per-class one-vs-rest values.") + "\n",
              "| Model | Accuracy | AUC | Sensitivity | Specificity |", "|---|---|---|---|---|"]
        for m, v in r["classifiers"].items():
            L.append(f"| {m} | {f3(v['accuracy'])} | {f3(v['auc'])} | {f3(v['sensitivity'])} | {f3(v['specificity'])} |")
        L.append("")
    L += ["## For the paper: how the Parts 2–3 validation images were drawn\n",
          "- PneumoniaMNIST: 50 validation images, 25 per ground-truth class (normal, pneumonia): the Phase 4 pilot sample (D35).",
          "- BRISC 3-class: 30 validation images, 10 per class (glioma, meningioma, pituitary): the full-run validation check sample.",
          "- RSNA Pneumonia: 40 validation images, 10 per view × ground-truth cell (AP / no opacity, AP / opacity, PA / no opacity, "
          "PA / opacity): the RSNA validation check sample.",
          "- In each case `numpy.random.default_rng(0)` draws without replacement within each class (or cell), classes / cells in "
          "the order listed, and the indices are sorted (`scripts/full_run.py`, `--n-per-class`). Validation images were used "
          "before only to choose each classifier's best epoch and for the pilots and checks.\n",
          "## For the paper: what `tests/test_bch.py` checks\n",
          "- Parameters: for BCH(255,163), (255,131) and (255,115), the generator polynomial (LCM of the minimal polynomials of "
          "α¹ … α^2t over GF(256), primitive polynomial x⁸ + x⁴ + x³ + x² + 1) has degree n − k = 92, 124, 140 with t = 12, 18, 21, "
          "and t + 1 would give a different k (so t is the largest for that k).",
          "- Encoder: systematic encoding of random messages, full length and shortened (40 information bits), gives words with "
          "all 2t syndromes zero (valid codewords).",
          "- Correction: 300 random error patterns per code, weight 1 … t, half on shortened words, are all corrected exactly "
          "(decoder status 'corrected', estimated error = true error).",
          "- Beyond t: with more than t errors (BCH(255,163), flip rate 0.12, 200 trials) the decoder either reports a failure, in "
          "which case the receiver keeps the received information bits unchanged, or miscorrects; failures do occur.",
          "- Separately (D73, D84): every pattern of weight ≤ t corrected in 10,000 patterns per code, and the decoder shortcut "
          "matched the full decoder on 100,000 random codewords per code (`scripts/bch_shortcut_proof.py`).\n"]
    return L


SIX = ["none", "quantum/gradcam@0.25", "rep3/uniform", "bch163/uniform", "bch131/uniform", "full"]
FAM_COLOR = {"none": "#555555", "full": "#1f77b4", "quantum": "#6baed6", "rep3": "#e6550d", "rep5": "#fdae6b",
             "bch163": "#31a354", "bch131": "#74c476", "bch115": "#006d2c"}


def figures(res, sfx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    dsn = {"pneumoniamnist": "PneumoniaMNIST", "brisc3": "BRISC (3-class)", "rsna": "RSNA Pneumonia"}
    fig, axes = plt.subplots(1, len(res), figsize=(6 * len(res), 5.2), squeeze=False)
    for ax, (ds, r) in zip(axes[0], res.items()):
        E = r["evaluators"]["0"]["all"]["results"]
        for s in TABLE_ORDER:
            e = E[f"gamma={G_PRIMARY}/{s}"]
            x = r["cost"][s]["extra_per_payload_bit_mean"]
            fam = s.split("/")[0] if "/" in s else s
            uni = s in ("none", "full") or s.endswith("/uniform")
            ax.errorbar(x, e["value"], yerr=[[e["value"] - e["ci95_low"]], [e["ci95_high"] - e["value"]]],
                        fmt="o" if uni else "s", ms=6 if uni else 4, color=FAM_COLOR[fam], mfc=FAM_COLOR[fam] if uni else "white",
                        capsize=2, lw=1)
            ax.annotate(display(s).replace("Selective ", "Sel. ").replace("Uniform ", "Uni. "), (x, e["value"]),
                        fontsize=5.5, xytext=(3, 2), textcoords="offset points")
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xlabel("Extra qubits per payload bit (mean)")
        ax.set_ylabel("Class-balanced agreement (DenseNet-121)")
        ax.set_title(f"{dsn[ds]}, γ = {G_PRIMARY}")
        ax.grid(alpha=0.3)
    fig.suptitle("Filled circles: uniform schemes; open squares: selective schemes. Bars: 95% CI." + (" DRY RUN" if sfx else ""), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"cc_test_agreement_vs_cost{sfx}.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(res), figsize=(5.5 * len(res), 4.5), squeeze=False)
    for ax, (ds, r) in zip(axes[0], res.items()):
        E = r["evaluators"]["0"]["all"]["results"]
        g = r["gammas"]
        for s in SIX:
            fam = s.split("/")[0] if "/" in s else s
            v = [E[f"gamma={x}/{s}"] for x in g]
            ax.plot(g, [e["value"] for e in v], marker="o", ms=3, color=FAM_COLOR[fam] if s != "quantum/gradcam@0.25" else "#08519c",
                    ls="--" if s == "quantum/gradcam@0.25" else "-", label=display(s) + (" (ρ = 0.25)" if s.startswith("quantum") else ""))
            ax.fill_between(g, [e["ci95_low"] for e in v], [e["ci95_high"] for e in v], alpha=0.15,
                            color=FAM_COLOR[fam] if s != "quantum/gradcam@0.25" else "#08519c")
        ax.set_xlabel("γ (amplitude damping)")
        ax.set_ylabel("Class-balanced agreement (DenseNet-121)")
        ax.set_title(dsn[ds] + (" DRY RUN" if sfx else ""))
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"cc_test_agreement_vs_gamma{sfx}.png", dpi=200)
    plt.close(fig)


def summary(a):
    if a.split == "test":
        chk = json.load(open(RES / "test_reproduction_check.json"))
        assert chk["pass"], "reproduction check failed or missing: results must not be read (D85)"
    res = {ds: analyse(load_for_summary(ds, a.split)) for ds in a.datasets if (OUT / f"{ds}_{a.split}_cc.npz").exists()}
    if a.split == "test":
        md, js, sfx = RES / "test.md", RES / "test.json", ""
    else:
        (RES / "dryrun").mkdir(parents=True, exist_ok=True)
        md, js, sfx = RES / "dryrun" / "dryrun.md", RES / "dryrun" / "dryrun.json", "_dryrun"
    save_json({"meta": run_metadata(), "results": res}, js)
    md.write_text("\n".join(report(res, a.split)) + "\n")
    figures(res, sfx)
    print("wrote", md, js)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["simulate", "check", "summary"])
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--stop-after-batches", type=int, default=0)
    a = ap.parse_args()
    {"simulate": simulate, "check": check, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
