"""Quantum code vs classical repetition at equal qubit cost, image level, validation images only (4 Dec 2026).
Rules, schemes, seeds and questions: IMPLEMENTATION_LOG.md, "Quantum vs classical codes — Part 2", fixed before running.

Images and channel draws are those of the earlier pilots: PneumoniaMNIST 50 (Phase 4 pilot, draw seed 2029),
BRISC 30 and RSNA 40 (full-run validation checks, draw seed 2030). Repetition copies 2-5 use a new stream (seed 4202);
copy 1 is the shared unprotected flip. Main pipeline only (syntax-only detection, edge interpolation).
Reuses scripts/full_run.py (loading, importance maps, quantum masks); src/qmit/transmit.py is not changed.

Usage:
  python scripts/classical_compare_part2.py simulate --dataset pneumoniamnist [--smoke]
  python scripts/classical_compare_part2.py simulate --dataset brisc3
  python scripts/classical_compare_part2.py simulate --dataset rsna
  python scripts/classical_compare_part2.py check        # reproduction check against the earlier runs
  python scripts/classical_compare_part2.py summary      # tables, Q1-Q3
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
from qmit.conceal import conceal
from qmit.data.datasets import jpeg_roundtrip, to_tensor
from qmit.evaluate import load_run
from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import gradcam_batched
from qmit.selection import qubit_cost, select_greedy, select_in_order
from qmit.train import predict
from qmit.utils import OUTPUTS, RESULTS, ROOT, get_device, git_commit, run_metadata, save_json

_sp = importlib.util.spec_from_file_location("full_run", ROOT / "scripts" / "full_run.py")
FR = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(FR)
_sp = importlib.util.spec_from_file_location("s7", ROOT / "scripts" / "stage7_summary.py")
S7 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(S7)

GAMMAS, RUNS, RHOS = FR.GAMMAS, 20, [0.1, 0.25, 0.5]
N_PER_CLASS = {"pneumoniamnist": 25, "brisc3": 10, "rsna": 10}
REP_SEED, TIE_SEED = 4202, 0
OUT = OUTPUTS / "classical_compare"
RES = RESULTS / "classical_compare"
EV_NAME = {0: "DenseNet-121 (main)", 1: "EfficientNet-B0 (second)"}


def schemes():
    """(name, kind, source, level): kind none / quantum / rep; level = rho (quantum) or budget b (rep), n for rep."""
    s = [("none", "none", None, None, 0), ("full", "quantum", "all", None, 0),
         ("rep3/uniform", "rep", "all", None, 3), ("rep5/uniform", "rep", "all", None, 5)]
    s += [(f"quantum/{src}@{rho}", "quantum", src, rho, 0) for rho in RHOS for src in ("fixedmap", "gradcam")]
    s += [(f"rep3/{src}@{b}", "rep", src, b, 3) for b in (0.5, 1.0, 1.5) for src in ("gradcam", "fixedmap", "variance", "shuffle")]
    s += [(f"rep5/{src}@2.0", "rep", src, 2.0, 5) for src in ("gradcam", "fixedmap")]
    return s


def channel_rng(ds, idx, g, r):
    if ds == "pneumoniamnist":                                   # Phase 4 pilot rule (D41)
        return np.random.default_rng([2029, int(idx), round(10000 * g), r])
    return np.random.default_rng([FR.CHANNEL_SEED, FR.DS[ds]["code"], 0, int(idx), round(10000 * g), r])   # full-run val


def build_modes(B, W, U, gammas):
    """modes[g, s, image, block] in {0 none, 1 quantum, 3 rep-3, 5 rep-5}; extra[g, s, image] = extra qubits."""
    S = schemes()
    n, nb = B.shape
    qsets = [("main", "none"), ("main", "full")] + [("main", f"{src}/weight@{rho}") for rho in RHOS
                                                   for src in ("fixedmap", "gradcam")]
    qm = FR.compute_masks(B, W, U, FR.pl_values(), gammas, qsets)          # (G, Sq, n, nb), same rule as the full run
    qidx = {"full": 1, **{f"quantum/{src}@{rho}": 2 + 2 * RHOS.index(rho) + ("fixedmap", "gradcam").index(src)
                          for rho in RHOS for src in ("fixedmap", "gradcam")}}
    modes = np.zeros((len(gammas), len(S), n, nb), np.int8)
    extra = np.zeros((len(gammas), len(S), n))
    c_q = qubit_cost(B)
    for si, (name, kind, src, lvl, nrep) in enumerate(S):
        if kind == "quantum":
            modes[:, si] = qm[:, qidx[name]].astype(np.int8)
            extra[:, si] = (qm[:, qidx[name]] * c_q[None]).sum(-1)
        elif kind == "rep":
            if src == "all":
                m = np.ones((n, nb), bool)
            else:
                m = np.zeros((n, nb), bool)
                tie = np.random.default_rng(TIE_SEED)
                for i in range(n):
                    cost, budget = (nrep - 1) * B[i], lvl * B[i].sum()
                    if src == "shuffle":
                        m[i] = select_in_order(np.argsort(-U[i].ravel(), kind="stable"), cost, budget)
                    else:
                        m[i] = select_greedy(W[src][i].ravel(), cost, budget, tie)
            modes[:, si] = (m * nrep)[None]
            extra[:, si] = ((nrep - 1) * B * m).sum(1)[None]
    return modes, extra


def deliver_modes(enc, mode, draw, extra_flips, pool):
    """Main pipeline with per-block mode: 0 unprotected (shared flips), 1 quantum codewords (shared pool indices),
    3 / 5 repetition (copy 1 = shared flips, copies 2.. = extra stream), majority vote per bit."""
    rx, pdam = [], np.zeros(len(enc.block_bits), bool)
    for i, bits in enumerate(enc.block_bits):
        B = len(bits)
        if mode[i] == 1:
            f = tx._codeword_flips(B, draw.codeword_index[i], pool)
        elif mode[i] in (3, 5):
            copies = np.vstack([draw.unprotected_flips[i][:B][None], extra_flips[i][:mode[i] - 1]])
            f = (copies.sum(0) > mode[i] // 2).astype(np.uint8)
        else:
            f = draw.unprotected_flips[i][:B]
        pdam[i] = bool(f.any())
        rx.append(bits ^ f)
    img, ok = jb.decode_image(enc, rx)
    return conceal(img, ok, "interp"), ok, pdam


_POOLS = {}


def job(args):
    j, ds, ds_code, idx, img, modes, gammas, runs = args
    enc = jb.parse(jb.encode(img))
    h = img.shape[0]
    G, S = len(gammas), modes.shape[1]
    ims = np.empty((G, runs, S, h, h), np.uint8)
    cnt = np.zeros((G, runs, S, 3), np.int16)               # intact, concealed, silent
    for gi, g in enumerate(gammas):
        if g not in _POOLS:
            _POOLS[g] = q.load_pool(g)
        pool, pu = _POOLS[g], q.p_unprotected(g)
        for r in range(runs):
            draw = tx.draw_channel(enc, pu, len(pool), channel_rng(ds, idx, g, r))
            erng = np.random.default_rng([REP_SEED, ds_code, int(idx), round(10000 * g), r])
            ex = [(erng.random((4, len(b))) < pu).astype(np.uint8) for b in enc.block_bits]
            for si in range(S):
                im, ok, pdam = deliver_modes(enc, modes[gi, si], draw, ex, pool)
                ims[gi, r, si] = im
                cnt[gi, r, si] = [(ok & ~pdam).sum(), (~ok).sum(), (ok & pdam).sum()]
    return j, ims, cnt


def simulate(a):
    ds, cfg = a.dataset, FR.DS[a.dataset]
    t0 = time.time()
    dev = get_device()
    sender, scfg, data, _ = load_run(cfg["sender"], "best", dev)
    evs = [(run, *load_run(run, "best", dev)[:1]) for run in cfg["evaluators"]]
    classes = data["classes"]
    K, size, g8 = len(classes), cfg["size"], cfg["size"] // 8
    xs, ys = data["folds"]["val"]
    rng = np.random.default_rng(FR.PICK_SEED)
    if cfg.get("views"):
        sel = (data["index"].fold == "val").to_numpy()
        views = data["arrays"]["view"][sel]
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero((views == v) & (ys == c)), N_PER_CLASS[ds], replace=False)
                                        for v in ("AP", "PA") for c in range(K)]))
    else:
        picks = np.sort(np.concatenate([rng.choice(np.flatnonzero(ys == c), N_PER_CLASS[ds], replace=False)
                                        for c in range(K)]))
    gammas, runs = GAMMAS, RUNS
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
    modes, extra = build_modes(B, W, U, gammas)
    ref_prob = np.stack([predict(m, to_tensor(refs).to(dev)) for _, m in evs])
    n, G, R, S = len(picks), len(gammas), runs, modes.shape[1]
    prob = np.empty((len(evs), n, G, R, S, K), np.float32)
    cnt = np.empty((n, G, R, S, 3), np.int16)
    jobs = [(j, ds, cfg["code"], int(picks[j]), x[j], modes[:, :, j], gammas, runs) for j in range(n)]
    with ProcessPoolExecutor(a.workers) as ex:
        for j, ims, c in ex.map(job, jobs, chunksize=1):
            t = to_tensor(ims.reshape(-1, size, size)).to(dev)
            for e, (_, m) in enumerate(evs):
                prob[e, j] = predict(m, t).reshape(G, R, S, K)
            cnt[j] = c
            if j % 10 == 0 or j == n - 1:
                print(f"{ds}: {j + 1}/{n} images, {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{ds}_val{'_smoke' if a.smoke else ''}.npz", git_commit=git_commit(), dataset=ds,
                        classes=np.array(classes), evaluators=np.array([e[0] for e in evs]), picks=picks, y=y,
                        gammas=np.array(gammas), runs=runs, schemes=np.array([s[0] for s in schemes()]), B=B,
                        modes=modes, extra=extra, ref_prob=ref_prob, prob=prob, counts=cnt,
                        sim_seconds=time.time() - t0)
    print(f"{ds}: done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- reproduction check


def check(a):
    out = {}
    for ds in ("pneumoniamnist", "brisc3", "rsna"):
        d = np.load(OUT / f"{ds}_val.npz")
        sch = [str(s) for s in d["schemes"]]
        if ds == "pneumoniamnist":
            o = np.load(OUTPUTS / "phase4" / "pilot_sim.npz")
            assert np.array_equal(o["picks"], d["picks"])
            osch = [str(s) for s in o["schemes"]]
            pairs = {"none": "none", "full": "full", **{f"quantum/{s}@{r}": f"{s}/weight@{r}" for s in ("fixedmap", "gradcam")
                                                         for r in (0.25, 0.5)}}
            res = {}
            for new, old in pairs.items():
                si, oi = sch.index(new), osch.index(old)
                c_eq = bool(np.array_equal(d["counts"][:, :, :, si], o["counts"][:, :, :, 0, oi, :3]))
                lab = (d["prob"][0][:, :, :, si].argmax(-1) == o["prob"][:, :, :, 0, oi].argmax(-1))
                res[new] = {"counts_equal": c_eq, "labels_equal_share": float(lab.mean()),
                            "max_prob_diff": float(np.abs(d["prob"][0][:, :, :, si] - o["prob"][:, :, :, 0, oi]).max())}
        else:
            o = np.load(OUTPUTS / "full" / f"{ds}_val.npz")
            assert np.array_equal(o["picks"], d["picks"])
            osch = [str(s) for s in o["settings"]]
            pairs = {"none": "main|none", "full": "main|full", **{f"quantum/{s}@{r}": f"main|{s}/weight@{r}"
                                                                  for s in ("fixedmap", "gradcam") for r in RHOS}}
            res = {}
            for new, old in pairs.items():
                si, oi = sch.index(new), osch.index(old)
                c_eq = bool(np.array_equal(d["counts"][:, :, :, si], o["counts"][:, :, :, oi, :3]))
                lab = d["prob"][:, :, :, :, si].argmax(-1) == o["prob"][:, :, :, :, oi].argmax(-1)
                res[new] = {"counts_equal": c_eq, "labels_equal_share": float(lab.mean()),
                            "max_prob_diff": float(np.abs(d["prob"][:, :, :, :, si] - o["prob"][:, :, :, :, oi]).max())}
        out[ds] = res
        for k, v in res.items():
            print(ds, k, v)
    out["pass"] = all(v["counts_equal"] and v["labels_equal_share"] == 1.0 for r in out.values() if isinstance(r, dict)
                      for v in r.values())
    RES.mkdir(parents=True, exist_ok=True)
    save_json(out, RES / "part2_reproduction_check.json")
    print("reproduction check pass:", out["pass"])


# ---------------------------------------------------------------- summary


def f3(e):
    return f"{e['value']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"


def fd(e):
    s = f"{e['value']:+.3f} [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}]"
    return s + (" *" if e["ci95_low"] > 0 or e["ci95_high"] < 0 else "")


def analyse(d):
    sch = [str(s) for s in d["schemes"]]
    gammas = [float(g) for g in d["gammas"]]
    y, B = d["y"], d["B"]
    K = len(d["classes"])
    n, R = len(y), int(d["runs"])
    nb = B.shape[1]
    st = S7.Stats(n, K)
    sumB = B.sum(1)
    res = {"dataset": str(d["dataset"]), "n_images": n, "runs": R, "gammas": gammas, "schemes": sch,
           "payload_bits_per_image_mean": float(sumB.mean()), "cost": {}, "blocks": {}, "evaluators": {}}
    for si, s in enumerate(sch):
        per = d["extra"][:, si] / sumB[None]                          # (G, n)
        res["cost"][s] = {"extra_per_payload_bit_mean": float(per.mean()), "min": float(per.min()), "max": float(per.max()),
                          "total_qubits_per_image_mean": float((sumB[None] + d["extra"][:, si]).mean()),
                          "protected_block_share": float((d["modes"][:, si] > 0).mean())}
    C = d["counts"].astype(np.float64)
    for gi, g in enumerate(gammas):
        for si, s in enumerate(sch):
            c = C[:, gi, :, si].sum(1) / (R * nb)                      # (n, 3)
            res["blocks"][f"gamma={g}/{s}"] = {k: S7.ci(*st.wmean(c[:, t], np.ones(n, bool)))
                                               for t, k in enumerate(("intact", "concealed", "silent"))}
    for e, ev in enumerate(d["evaluators"]):
        ref = d["ref_prob"][e].argmax(1)
        present = [c for c in range(K) if (ref == c).any()]
        Pe = d["prob"][e]
        E = {"run": str(ev), "name": EV_NAME[e], "results": {}, "differences": {}}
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
            for src in ("fixedmap", "gradcam"):
                diff("rep3/uniform", f"quantum/{src}@0.25")                                   # Q1
                diff("rep3/uniform", f"rep5/{src}@2.0")                                       # Q3
                for other in ("variance", "shuffle"):
                    diff(f"rep3/{src}@1.0", f"rep3/{other}@1.0")                              # Q2
        res["evaluators"][str(e)] = E
    return res


def tables(res, d_all):
    L = []
    for ds, r in res.items():
        L += [f"## {ds}: {r['n_images']} validation images, {r['runs']} runs, mean payload {r['payload_bits_per_image_mean']:.0f} bits per image\n",
              "### Cost of every scheme\n",
              "| Scheme | Extra qubits per payload bit, mean (range) | Total qubits per image, mean | Protected block share |",
              "|---|---|---|---|"]
        for s, c in r["cost"].items():
            L.append(f"| {s} | {c['extra_per_payload_bit_mean']:.2f} ({c['min']:.2f}–{c['max']:.2f}) | "
                     f"{c['total_qubits_per_image_mean']:,.0f} | {c['protected_block_share']:.3f} |")
        L.append("")
        for e, E in r["evaluators"].items():
            L += [f"### Class-balanced agreement, {E['name']}\n",
                  "| Scheme | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |",
                  "|---|" + "---|" * len(r["gammas"])]
            for s in r["schemes"]:
                L.append(f"| {s} | " + " | ".join(f"{E['results'][f'gamma={g}/{s}']['value']:.3f}" for g in r["gammas"]) + " |")
            g = max(r["gammas"])
            L += ["", f"At γ = {g:g} with 95% CIs: " + "; ".join(f"{s} {f3(E['results'][f'gamma={g}/{s}'])}" for s in r["schemes"]), ""]
            L += [f"#### Paired differences (95% bootstrap CI; * = excludes 0), {E['name']}\n",
                  "| Comparison | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |", "|---|" + "---|" * len(r["gammas"])]
            keys = sorted({k.split("/", 1)[1] for k in E["differences"]}, key=lambda k: (k.split(" - ")[1][:4], k))
            for k in keys:
                L.append(f"| {k} | " + " | ".join(fd(E["differences"][f"gamma={g}/{k}"]) for g in r["gammas"]) + " |")
            L.append("")
        L += ["### Block fates (share of blocks intact / concealed / silent), mean over images and runs\n",
              "| Scheme | " + " | ".join(f"γ={g:g}" for g in r["gammas"]) + " |", "|---|" + "---|" * len(r["gammas"])]
        for s in r["schemes"]:
            L.append(f"| {s} | " + " | ".join(
                "{:.3f} / {:.3f} / {:.3f}".format(*[r["blocks"][f"gamma={g}/{s}"][k]["value"] for k in ("intact", "concealed", "silent")])
                for g in r["gammas"]) + " |")
        L.append("")
    return L


def summary(a):
    sfx = "_smoke" if a.smoke else ""
    res, d_all = {}, {}
    for ds in a.datasets:
        p = OUT / f"{ds}_val{sfx}.npz"
        if p.exists():
            d_all[ds] = np.load(p)
            res[ds] = analyse(d_all[ds])
    RES.mkdir(parents=True, exist_ok=True)
    save_json({"meta": run_metadata(), "results": res}, RES / f"part2{sfx}.json")
    head = ["# Quantum code vs classical repetition at equal qubit cost — image level (Part 2), validation images only\n",
            "Generated by `python scripts/classical_compare_part2.py summary`. Rules fixed before running "
            "(IMPLEMENTATION_LOG.md, 4 Dec 2026). Class-balanced agreement against each evaluator's label on the "
            "error-free JPEG-75 image; 95% bootstrap CI over images (2000 resamples, seed 12345, runs averaged inside "
            "each image; paired: the same resamples for both schemes). Cost = extra qubits per payload bit (side "
            "channel identical for every scheme, not counted). Main pipeline (syntax-only detection, edge "
            "interpolation). No test set.\n"]
    (RES / f"part2{sfx}.md").write_text("\n".join(head + tables(res, d_all)) + "\n")
    print(f"wrote {RES / f'part2{sfx}.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["simulate", "check", "summary"])
    ap.add_argument("--dataset", choices=list(N_PER_CLASS))
    ap.add_argument("--datasets", nargs="+", default=list(N_PER_CLASS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"simulate": simulate, "check": check, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
