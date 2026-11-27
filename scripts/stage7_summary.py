"""Stage 7 pilot analysis: IDEAL CODE, PILOT ONLY. Rules: IMPLEMENTATION_LOG.md, Stage 7 (fixed before running).

Reads outputs/stage7/sim_<dataset>.npz (from stage7_pilot.py).
Bootstrap: 2000 resamples of images, seed 12345, the same resamples for every scheme (paired differences).

Usage: python scripts/stage7_summary.py [--smoke] [--tag TAG]
Writes results/stage7_pilot/<dataset>.{json,md} and results/stage7_pilot/summary.md.
With --tag (Stage 7b, e.g. 7b_effb0): reads sim_<dataset>_<tag>.npz and writes to results/stage7b_pilot/<tag>/.
"""
import argparse

import numpy as np

from qmit.utils import OUTPUTS, RESULTS, run_metadata, save_json

LABEL = "IDEAL CODE, PILOT ONLY"
OUT = RESULTS / "stage7_pilot"
DATASETS = ["pneumoniamnist", "brisc3", "rsna"]
N_BOOT, BOOT_SEED = 2000, 12345
RULE_RHO, RULE_GAMMAS = 0.2, (0.01, 0.02, 0.04)


def ci(point, boot):
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], method="nearest")
    return {"value": float(point), "ci95_low": float(lo), "ci95_high": float(hi)}


def psnr(m):
    m = np.asarray(m, float)
    return np.where(m > 0, 10 * np.log10(255.0 ** 2 / np.maximum(m, 1e-12)), np.inf)


class Stats:
    """Point estimates and bootstrap distributions over one set of images."""

    def __init__(self, n, K):
        rng = np.random.default_rng(BOOT_SEED)
        self.idx = rng.integers(0, n, (N_BOOT, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in self.idx]).astype(float)
        self.one = np.ones((1, n))
        self.K = K

    def _both(self, f):
        return f(self.one)[0], f(self.C)

    def wmean(self, x, m):
        return self._both(lambda C: (C[:, m] @ x[m]) / np.where(C[:, m].sum(1) > 0, C[:, m].sum(1), np.nan))

    def auc(self, scores, y):
        """scores (runs, n, K); AUC vs ground truth per run, averaged over runs; macro one-vs-rest if K > 2."""
        cls = [1] if self.K == 2 else list(range(self.K))
        pt, bt = [], []
        for c in cls:
            p, q = np.flatnonzero(y == c), np.flatnonzero(y != c)
            s = scores[..., c]
            M = ((s[:, p, None] > s[:, None, q]) + 0.5 * (s[:, p, None] == s[:, None, q])).mean(0)
            f = lambda C: np.einsum("bi,ij,bj->b", C[:, p], M, C[:, q]) / (C[:, p].sum(1) * C[:, q].sum(1))
            a, b = self._both(f)
            pt.append(a); bt.append(b)
        return np.mean(pt), np.mean(bt, 0)

    def median(self, x):
        return np.median(x), np.median(x[self.idx], 1)


def analyse(ds, sfx=""):
    """sfx: simulation file suffix, e.g. "", "_smoke", "_7b_effb0"."""
    d = np.load(OUTPUTS / "stage7" / f"sim_{ds}{sfx}.npz")
    classes, y, view = [str(c) for c in d["classes"]], d["y"], d["view"]
    gammas, rhos, schemes, K = list(d["gammas"]), list(d["rhos"]), list(d["schemes"]), len(d["classes"])
    prob, ref_prob, has_reg = d["prob"], d["ref_prob"], d["has_region"]
    ref = ref_prob.argmax(1)
    subsets = {"all": np.ones(len(y), bool)}
    if ds == "rsna":
        subsets.update({"AP": view == "AP", "PA": view == "PA"})
    res = {"label": LABEL, "meta": run_metadata(), "simulation_git_commit": str(d["git_commit"]), "dataset": ds,
           "evaluator": str(d["evaluator"]), "evaluator_epoch": int(d["evaluator_epoch"]),
           "detect": str(d["detect"]), "fill": str(d["fill"]), "runs": int(d["runs"]), "gammas": gammas, "rhos": rhos,
           "schemes": schemes, "classes": classes, "n_images": int(len(y)),
           "reference_vs_libjpeg_label_mismatches": int(d["ref_vs_libjpeg_mismatch"]),
           "flat_floor": {"levels": d["flat_levels"].tolist(),
                          "predicted": [classes[k] for k in d["flat_prob"].argmax(1)],
                          "prob": d["flat_prob"].round(4).tolist(),
                          "class_balanced_agreement": 1 / K, "auc": 0.5,
                          "note": "per-class agreement is 1 for the predicted class and 0 for the others"},
           "subsets": {}}
    for sub, m in subsets.items():
        st = Stats(int(m.sum()), K)
        ys, refs, hr = y[m], ref[m], has_reg[m]
        present = [c for c in range(K) if (refs == c).any()]
        R = {"n": int(m.sum()), "ground_truth_counts": {classes[c]: int((ys == c).sum()) for c in range(K)},
             "reference_counts": {classes[c]: int((refs == c).sum()) for c in range(K)},
             "region_images": int(hr.sum())}
        a, b = st.auc(ref_prob[m][None], ys)
        R["clean_auc"] = ci(a, b)
        boots, R["results"] = {}, {}
        for gi, g in enumerate(gammas):
            for ri, r in enumerate(rhos):
                for si, s in enumerate(schemes):
                    P = prob[m][:, gi, ri, si]                                   # (n, runs, K)
                    agree = (P.argmax(-1) == refs[:, None]).mean(1)
                    pc = {c: st.wmean(agree, refs == c) for c in present}
                    cb = (np.mean([v[0] for v in pc.values()]), np.nanmean([v[1] for v in pc.values()], 0))
                    au = st.auc(P.transpose(1, 0, 2), ys)
                    cs = d["concealed_share"][m][:, gi, ri, si].mean(1)
                    e = {"class_balanced_agreement": ci(*cb), "auc": ci(*au),
                         "per_class_agreement": {classes[c]: ci(*v) for c, v in pc.items()},
                         "concealed_share": ci(*st.wmean(cs, np.ones(len(cs), bool))),
                         "psnr_whole_median": ci(*st.median(psnr(d["mse"][m][:, gi, ri, si])))}
                    if hr.any():
                        pr = psnr(d["mse_region"][m][hr, gi, ri, si])
                        sr = Stats(int(hr.sum()), K)
                        e["psnr_region_median"] = ci(*sr.median(pr))
                        e["region_error_free_share"] = float(np.isinf(pr).mean())
                    key = f"gamma={g}/rho={r}/{s}"
                    R["results"][key] = e
                    boots[key] = (cb, au)
        # paired differences Grad-CAM - variance
        R["gradcam_minus_variance"] = {}
        for g in gammas:
            for r in rhos:
                G, V = boots[f"gamma={g}/rho={r}/gradcam"], boots[f"gamma={g}/rho={r}/variance"]
                R["gradcam_minus_variance"][f"gamma={g}/rho={r}"] = {
                    "class_balanced_agreement": ci(G[0][0] - V[0][0], G[0][1] - V[0][1]),
                    "auc": ci(G[1][0] - V[1][0], G[1][1] - V[1][1])}
        res["subsets"][sub] = R
    # go/no-go conditions (rule uses "all")
    conds = []
    for g in RULE_GAMMAS:
        if g not in gammas:
            continue
        dd = res["subsets"]["all"]["gradcam_minus_variance"][f"gamma={g}/rho={RULE_RHO}"]
        for k in ("class_balanced_agreement", "auc"):
            conds.append({"gamma": g, "metric": k, "diff": dd[k], "ci_above_zero": dd[k]["ci95_low"] > 0})
    res["rule_conditions"] = conds
    res["passes"] = bool(conds) and all(c["ci_above_zero"] for c in conds) and len(conds) == 2 * len(RULE_GAMMAS)
    return res


def f3(e):
    return "–" if e is None else f"{e['value']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"


def fdb(e):
    s = lambda x: "inf" if np.isinf(x) else f"{x:.1f}"
    return "–" if e is None else f"{s(e['value'])} [{s(e['ci95_low'])}, {s(e['ci95_high'])}]"


def fdiff(e):
    return f"{e['value']:+.3f} [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}]"


def floor_lines(res):
    fl = res["flat_floor"]
    L = ["| Grey level | Predicted | " + " | ".join(f"P({c})" for c in res["classes"]) + " |",
         "|---|---|" + "---|" * len(res["classes"])]
    for lv, p, pr in zip(fl["levels"], fl["predicted"], fl["prob"]):
        L.append(f"| {lv} | {p} | " + " | ".join(f"{x:.3f}" for x in pr) + " |")
    L.append(f"\nFloor: per-class agreement 1 for the predicted class, 0 for the others; class-balanced agreement "
             f"{fl['class_balanced_agreement']:.3f}; AUC 0.500.")
    return L


def dataset_md(res, cmd):
    ds, classes = res["dataset"], res["classes"]
    L = [f"# Pilot: {ds} — {LABEL}\n",
         f"Generated by `{cmd}`. Evaluator `{res['evaluator']}` (epoch {res['evaluator_epoch']}). "
         f"{res['n_images']} test images, {res['runs']} channel runs, {res['detect']} detection, {res['fill']} fill. "
         "Values: estimate [95% bootstrap CI over images]. Agreement is against the evaluator label on the error-free "
         "JPEG-75 image; AUC is against the ground truth, per run, averaged over runs. PSNR: median over images.\n",
         f"Reference (our decode) vs libjpeg label mismatches: {res['reference_vs_libjpeg_label_mismatches']}.\n",
         "## Flat-image floor\n"] + floor_lines(res)
    for sub, R in res["subsets"].items():
        L += [f"\n## Subset: {sub} (n = {R['n']}; ground truth {R['ground_truth_counts']}; reference labels "
              f"{R['reference_counts']}; images with an expert region {R['region_images']})\n",
              f"Clean JPEG-75 AUC on these images (ceiling): {f3(R['clean_auc'])}.\n",
              "| gamma | rho | Scheme | Class-balanced agreement | AUC | " + " | ".join(f"Agree: {c}" for c in classes)
              + " | Concealed share | PSNR region (dB) | PSNR whole (dB) |",
              "|---|---|---|---|---|" + "---|" * len(classes) + "---|---|---|"]
        for key, e in R["results"].items():
            g, r, s = key.split("/")
            L.append(f"| {g[6:]} | {r[4:]} | {s} | {f3(e['class_balanced_agreement'])} | {f3(e['auc'])} | "
                     + " | ".join(f3(e["per_class_agreement"].get(c)) for c in classes)
                     + f" | {f3(e['concealed_share'])} | {fdb(e.get('psnr_region_median'))} | "
                       f"{fdb(e['psnr_whole_median'])} |")
        L += ["\n### Grad-CAM minus variance (paired)\n",
              "| gamma | rho | Class-balanced agreement | AUC |\n|---|---|---|---|"]
        for key, e in R["gradcam_minus_variance"].items():
            g, r = key.split("/")
            L.append(f"| {g[6:]} | {r[4:]} | {fdiff(e['class_balanced_agreement'])} | {fdiff(e['auc'])} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = RESULTS / "stage7b_pilot" / a.tag if a.tag else OUT
    out.mkdir(parents=True, exist_ok=True)
    sfx = ("_" + a.tag if a.tag else "") + ("_smoke" if a.smoke else "")
    cmd = "python scripts/stage7_summary.py" + (f" --tag {a.tag}" if a.tag else "") + (" --smoke" if a.smoke else "")
    stage = "Stage 7b" if a.tag else "Stage 7"
    allres = {}
    for ds in DATASETS:
        res = analyse(ds, sfx)
        allres[ds] = res
        save_json(res, out / f"{ds}{sfx}.json")
        (out / f"{ds}{sfx}.md").write_text("\n".join(dataset_md(res, cmd)) + "\n")
    go = allres["rsna"]["passes"] and (allres["pneumoniamnist"]["passes"] or allres["brisc3"]["passes"])
    L = [f"# {stage} pilot summary — {LABEL}\n",
         "Evaluators: " + ", ".join(f"{ds} `{r['evaluator']}`" for ds, r in allres.items()) + ".\n",
         f"Generated by `{cmd}`. Full tables: `<dataset>{sfx}.md` in this folder.\n",
         "## Go/no-go (rule fixed before running)\n",
         f"Pass = Grad-CAM minus variance has a paired 95% CI above zero for class-balanced agreement and AUC, "
         f"at rho = {RULE_RHO}, for each gamma in {list(RULE_GAMMAS)}. GO = RSNA passes and at least one other dataset passes.\n",
         "| Dataset | gamma | Diff. class-balanced agreement | Diff. AUC | Both above zero |\n|---|---|---|---|---|"]
    for ds, res in allres.items():
        by_g = {}
        for c in res["rule_conditions"]:
            by_g.setdefault(c["gamma"], {})[c["metric"]] = c
        for g, cc in by_g.items():
            L.append(f"| {ds} | {g} | {fdiff(cc['class_balanced_agreement']['diff'])} | {fdiff(cc['auc']['diff'])} | "
                     f"{'yes' if all(x['ci_above_zero'] for x in cc.values()) else 'no'} |")
    L.append("\n" + ", ".join(f"{ds}: {'PASS' if r['passes'] else 'FAIL'}" for ds, r in allres.items()))
    L.append(f"\n**Decision: {'GO' if go else 'NO-GO'}.**\n")
    L.append(f"## Headline at rho = {RULE_RHO}: class-balanced agreement / AUC\n")
    for ds, res in allres.items():
        for sub, R in res["subsets"].items():
            L += [f"### {ds}, {sub} (n = {R['n']}; clean AUC {f3(R['clean_auc'])}; floor: class-balanced agreement "
                  f"{res['flat_floor']['class_balanced_agreement']:.3f}, AUC 0.500)\n",
                  "| gamma | " + " | ".join(res["schemes"]) + " |", "|---|" + "---|" * len(res["schemes"])]
            for g in res["gammas"]:
                cells = []
                for s in res["schemes"]:
                    e = R["results"][f"gamma={g}/rho={RULE_RHO}/{s}"]
                    cells.append(f"{e['class_balanced_agreement']['value']:.3f} / {e['auc']['value']:.3f}")
                L.append(f"| {g} | " + " | ".join(cells) + " |")
            L.append("")
    L.append("## Flat-image floor (predicted class per grey level)\n")
    L.append("| Dataset | " + " | ".join(str(v) for v in allres["rsna"]["flat_floor"]["levels"]) + " |")
    L.append("|---|" + "---|" * len(allres["rsna"]["flat_floor"]["levels"]))
    for ds, res in allres.items():
        L.append(f"| {ds} | " + " | ".join(res["flat_floor"]["predicted"]) + " |")
    save_json({"label": LABEL, "go": go, "passes": {ds: r["passes"] for ds, r in allres.items()}},
              out / f"decision{sfx}.json")
    (out / f"summary{sfx}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
