"""Stage 7b analysis: IDEAL CODE, PILOT ONLY. Rules: IMPLEMENTATION_LOG.md, Stage 7b (fixed before running).

1. Expert schemes on the lesion subset (BRISC: all 200 images; RSNA: the 100 ground-truth opacity images,
   also AP / PA), with none, random, spread, variance and Grad-CAM on the same images.
2. Clean test AUC of both evaluators (DenseNet-121, EfficientNet-B0).
3. Go/no-go with the EfficientNet-B0 evaluator (computed by `stage7_summary.py --tag 7b_effb0`; collected here).

Usage: python scripts/stage7b_summary.py
Reads outputs/stage7/sim_<dataset>_7b_{densenet,effb0}.npz, results/runs/*/test_predictions.csv,
results/stage7b_pilot/7b_effb0/*.json
Writes results/stage7b_pilot/{expert_7b_densenet,expert_7b_effb0,evaluators}.{json,md} and summary.md
"""
import importlib.util
import json

import numpy as np
import pandas as pd

from qmit.data import rsna
from qmit.metrics import bootstrap
from qmit.utils import OUTPUTS, RESULTS, ROOT, run_metadata, save_json

LABEL = "IDEAL CODE, PILOT ONLY"
OUT = RESULTS / "stage7b_pilot"
TAGS = {"7b_densenet": "DenseNet-121 (seed 1)", "7b_effb0": "EfficientNet-B0 (seed 2)"}
PAIRS = [("expert_near", "expert"), ("expert_near", "gradcam"), ("expert", "gradcam")]
SHOW_RHO = 0.2
EVALUATORS = {
    "pneumoniamnist": {"DenseNet-121": "pn_evaluator_densenet121_jpeg75", "EfficientNet-B0": "pn_evaluator2_efficientnet_b0"},
    "brisc3": {"DenseNet-121": "brisc3_evaluator_densenet121", "EfficientNet-B0": "brisc3_evaluator2_efficientnet_b0"},
    "rsna": {"DenseNet-121": "rsna_evaluator_densenet121_128", "EfficientNet-B0": "rsna_evaluator2_efficientnet_b0_128"}}

sp = importlib.util.spec_from_file_location("s7", ROOT / "scripts" / "stage7_summary.py")
s7 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s7)
Stats, ci, psnr, f3, fdb, fdiff = s7.Stats, s7.ci, s7.psnr, s7.f3, s7.fdb, s7.fdiff


def expert_analysis(ds, tag):
    d = np.load(OUTPUTS / "stage7" / f"sim_{ds}_{tag}.npz")
    classes = [str(c) for c in d["classes"]]
    y, view, has = d["y"], d["view"], d["has_region"]
    gammas, rhos, schemes, K = list(d["gammas"]), list(d["rhos"]), list(d["schemes"]), len(classes)
    assert "expert_near" in schemes
    ref = d["ref_prob"].argmax(1)
    if ds == "rsna":
        assert np.array_equal(has, y == 1), "RSNA lesion images must be exactly the opacity images"
        subsets = {"opacity, all": has, "opacity, AP": has & (view == "AP"), "opacity, PA": has & (view == "PA")}
    else:
        assert has.all()
        subsets = {"all": has}
    res = {"label": LABEL, "meta": run_metadata(), "dataset": ds, "evaluator": str(d["evaluator"]),
           "simulation_git_commit": str(d["git_commit"]), "classes": classes, "schemes": schemes,
           "gammas": gammas, "rhos": rhos, "subsets": {}}
    for sub, m in subsets.items():
        st, refs = Stats(int(m.sum()), K), ref[m]
        present = [c for c in range(K) if (refs == c).any()]
        R = {"n": int(m.sum()), "reference_counts": {classes[c]: int((refs == c).sum()) for c in range(K)}}
        if ds == "rsna":
            R["clean_opacity_call_rate"] = ci(*st.wmean((refs == 1).astype(float), np.ones(len(refs), bool)))
        else:
            R["clean_auc"] = ci(*st.auc(d["ref_prob"][m][None], y[m]))
        boots, R["results"] = {}, {}
        for gi, g in enumerate(gammas):
            for ri, r in enumerate(rhos):
                for si, s in enumerate(schemes):
                    P = d["prob"][m][:, gi, ri, si]
                    agree = (P.argmax(-1) == refs[:, None]).mean(1)
                    pc = {c: st.wmean(agree, refs == c) for c in present}
                    cb = (np.mean([v[0] for v in pc.values()]), np.nanmean([v[1] for v in pc.values()], 0))
                    if ds == "rsna":
                        sec = st.wmean((P.argmax(-1) == 1).mean(1), np.ones(len(refs), bool))
                    else:
                        sec = st.auc(P.transpose(1, 0, 2), y[m])
                    pr = psnr(d["mse_region"][m][:, gi, ri, si])
                    key = f"gamma={g}/rho={r}/{s}"
                    R["results"][key] = {
                        "class_balanced_agreement": ci(*cb),
                        "per_class_agreement": {classes[c]: ci(*v) for c, v in pc.items()},
                        ("opacity_call_rate" if ds == "rsna" else "auc"): ci(*sec),
                        "psnr_lesion_median": ci(*st.median(pr)),
                        "lesion_error_free_share": float(np.isinf(pr).mean()),
                        "concealed_share": ci(*st.wmean(d["concealed_share"][m][:, gi, ri, si].mean(1),
                                                         np.ones(len(refs), bool)))}
                    boots[key] = (cb, sec)
        R["paired_differences"] = {}
        for g in gammas:
            for r in rhos:
                for a_, b_ in PAIRS:
                    A, B = boots[f"gamma={g}/rho={r}/{a_}"], boots[f"gamma={g}/rho={r}/{b_}"]
                    R["paired_differences"][f"gamma={g}/rho={r}/{a_}-{b_}"] = {
                        "class_balanced_agreement": ci(A[0][0] - B[0][0], A[0][1] - B[0][1]),
                        ("opacity_call_rate" if ds == "rsna" else "auc"): ci(A[1][0] - B[1][0], A[1][1] - B[1][1])}
        res["subsets"][sub] = R
    return res


def expert_md(allres, tag):
    L = [f"# Stage 7b: expert schemes on images with a lesion — {LABEL}\n",
         f"Generated by `python scripts/stage7b_summary.py`. Evaluator: {TAGS[tag]}. "
         "'expert' = lesion only; 'expert_near' = lesion, then other blocks nearest the lesion first. "
         "Values: estimate [95% bootstrap CI over images]. Agreement vs the evaluator label on the error-free JPEG-75 "
         "image; BRISC AUC vs ground truth (macro, per run, averaged over runs); RSNA opacity call rate = share of runs "
         "labelled opacity (all images here are ground-truth opacity). PSNR inside the lesion: median over images.\n"]
    for ds, res in allres.items():
        sec = "Opacity call rate" if ds == "rsna" else "AUC"
        sk = "opacity_call_rate" if ds == "rsna" else "auc"
        for sub, R in res["subsets"].items():
            clean = (f"clean opacity call rate {f3(R['clean_opacity_call_rate'])}" if ds == "rsna"
                     else f"clean AUC {f3(R['clean_auc'])}")
            L += [f"## {ds}, {sub} (n = {R['n']}; reference labels {R['reference_counts']}; {clean})\n",
                  f"| gamma | rho | Scheme | Class-balanced agreement | {sec} | "
                  + " | ".join(f"Agree: {c}" for c in res["classes"]) + " | PSNR lesion (dB) | Lesion error-free | Concealed share |",
                  "|---|---|---|---|---|" + "---|" * len(res["classes"]) + "---|---|---|"]
            for key, e in R["results"].items():
                g, r, s = key.split("/")
                L.append(f"| {g[6:]} | {r[4:]} | {s} | {f3(e['class_balanced_agreement'])} | {f3(e[sk])} | "
                         + " | ".join(f3(e["per_class_agreement"].get(c)) for c in res["classes"])
                         + f" | {fdb(e['psnr_lesion_median'])} | {e['lesion_error_free_share']:.2f} | "
                           f"{f3(e['concealed_share'])} |")
            L += [f"\n### Paired differences ({sub})\n", f"| gamma | rho | Pair | Class-balanced agreement | {sec} |",
                  "|---|---|---|---|---|"]
            for key, e in R["paired_differences"].items():
                g, r, pair = key.split("/")
                L.append(f"| {g[6:]} | {r[4:]} | {pair} | {fdiff(e['class_balanced_agreement'])} | {fdiff(e[sk])} |")
            L.append("")
    return L


def evaluator_table():
    res, L = {"meta": run_metadata(), "results": {}}, []
    idx, _ = rsna.build_index()
    view = rsna.load_arrays(idx, (128,))[128]["view"][(idx.fold == "test").to_numpy()]
    L += ["| Dataset | Evaluator | Run | Seed | Best epoch | Subset | n | AUC, JPEG-75 test | AUC, original test | "
          "Accuracy, JPEG-75 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, evs in EVALUATORS.items():
        for name, run in evs.items():
            p = pd.read_csv(RESULTS / "runs" / run / "test_predictions.csv")
            ts = json.load(open(RESULTS / "runs" / run / "train_summary.json"))
            import yaml
            cfg = yaml.safe_load(open(RESULTS / "runs" / run / "config.yaml"))
            classes = [c[5:-7] for c in p.columns if c.startswith("prob_") and c.endswith("_jpeg75")]
            y = p.label.to_numpy()
            subs = {"all": np.ones(len(y), bool)}
            if ds == "rsna":
                subs.update({"AP": view == "AP", "PA": view == "PA"})
            for sub, m in subs.items():
                row = {}
                for v in ("jpeg75", "original"):
                    prob = np.stack([p[f"prob_{c}_{v}"] for c in classes], 1)
                    row[v] = bootstrap(y[m], prob[m], classes)["metrics"]
                ak = "auc" if len(classes) == 2 else "auc_macro"
                res["results"][f"{ds}/{name}/{sub}"] = {"run": run, "seed": cfg["seed"], "best_epoch": ts["best_epoch"],
                                                       "n": int(m.sum()), **row}
                L.append(f"| {ds} | {name} | `{run}` | {cfg['seed']} | {ts['best_epoch']} | {sub} | {m.sum()} | "
                         f"{f3(row['jpeg75'][ak])} | {f3(row['original'][ak])} | {f3(row['jpeg75']['accuracy'])} |")
    return res, L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = [f"# Stage 7b pilot summary — {LABEL}\n",
         "Generated by `python scripts/stage7b_summary.py` (after `stage7_summary.py --tag 7b_effb0`). "
         "Rules: IMPLEMENTATION_LOG.md, Stage 7b. Same 200-image samples, seeds and channel as Stage 7.\n"]

    # 2. evaluators
    ev, L = evaluator_table()
    save_json(ev, OUT / "evaluators.json")
    (OUT / "evaluators.md").write_text("# Clean test results of both evaluators\n\nGenerated by "
                                       "`python scripts/stage7b_summary.py`. 95% bootstrap CI over test images "
                                       "(2000 resamples). BRISC AUC is macro one-vs-rest.\n\n" + "\n".join(L) + "\n")
    S += ["## 1. Clean test AUC of both evaluators (whole test set)\n"] + L + [""]

    # 3. go/no-go with EfficientNet-B0
    dec = json.load(open(OUT / "7b_effb0" / "decision_7b_effb0.json"))
    S += ["## 2. Go/no-go with the EfficientNet-B0 evaluator (same rule as Stage 7)\n",
          "Grad-CAM − variance, rho = 0.2, paired 95% CI; pass = both CIs above zero for each gamma. "
          "Full tables: `7b_effb0/`. Stage 7 (DenseNet-121) values for comparison.\n",
          "| Dataset | gamma | EfficientNet-B0: diff. agreement | EfficientNet-B0: diff. AUC | Both above zero | "
          "DenseNet-121: diff. agreement | DenseNet-121: diff. AUC |", "|---|---|---|---|---|---|---|"]
    for ds in EVALUATORS:
        e2 = json.load(open(OUT / "7b_effb0" / f"{ds}_7b_effb0.json"))
        e1 = json.load(open(RESULTS / "stage7_pilot" / f"{ds}.json"))
        for c in [c for c in e2["rule_conditions"] if c["metric"] == "class_balanced_agreement"]:
            g = c["gamma"]
            d2 = e2["subsets"]["all"]["gradcam_minus_variance"][f"gamma={g}/rho=0.2"]
            d1 = e1["subsets"]["all"]["gradcam_minus_variance"][f"gamma={g}/rho=0.2"]
            ok = d2["class_balanced_agreement"]["ci95_low"] > 0 and d2["auc"]["ci95_low"] > 0
            S.append(f"| {ds} | {g} | {fdiff(d2['class_balanced_agreement'])} | {fdiff(d2['auc'])} | "
                     f"{'yes' if ok else 'no'} | {fdiff(d1['class_balanced_agreement'])} | {fdiff(d1['auc'])} |")
    S.append("\n" + ", ".join(f"{ds}: {'PASS' if v else 'FAIL'}" for ds, v in dec["passes"].items()))
    S.append(f"\n**Decision with EfficientNet-B0: {'GO' if dec['go'] else 'NO-GO'}.**\n")

    # 1. expert schemes
    S.append(f"## 3. Expert schemes on images with a lesion (rho = {SHOW_RHO})\n")
    for tag in TAGS:
        allres = {ds: expert_analysis(ds, tag) for ds in ("brisc3", "rsna")}
        save_json(allres, OUT / f"expert_{tag}.json")
        (OUT / f"expert_{tag}.md").write_text("\n".join(expert_md(allres, tag)) + "\n")
        S.append(f"### Evaluator: {TAGS[tag]} (full tables: `expert_{tag}.md`)\n")
        for ds, res in allres.items():
            sk, sec = ("opacity_call_rate", "opacity call rate") if ds == "rsna" else ("auc", "AUC")
            for sub, R in res["subsets"].items():
                clean = (f"clean opacity call rate {R['clean_opacity_call_rate']['value']:.3f}" if ds == "rsna"
                         else f"clean AUC {R['clean_auc']['value']:.3f}")
                S += [f"**{ds}, {sub}** (n = {R['n']}; {clean}). Cells: class-balanced agreement / {sec} / "
                      "median PSNR inside the lesion (dB).\n",
                      "| gamma | " + " | ".join(res["schemes"]) + " |", "|---|" + "---|" * len(res["schemes"])]
                for g in res["gammas"]:
                    cells = []
                    for s in res["schemes"]:
                        e = R["results"][f"gamma={g}/rho={SHOW_RHO}/{s}"]
                        pv = e["psnr_lesion_median"]["value"]
                        cells.append(f"{e['class_balanced_agreement']['value']:.3f} / {e[sk]['value']:.3f} / "
                                     f"{'inf' if np.isinf(pv) else f'{pv:.1f}'}")
                    S.append(f"| {g} | " + " | ".join(cells) + " |")
                S += ["", f"Paired differences at rho = {SHOW_RHO} (class-balanced agreement; {sec}):\n",
                      "| gamma | " + " | ".join(f"{a}−{b}" for a, b in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
                for g in res["gammas"]:
                    cells = []
                    for a_, b_ in PAIRS:
                        e = R["paired_differences"][f"gamma={g}/rho={SHOW_RHO}/{a_}-{b_}"]
                        cells.append(f"{fdiff(e['class_balanced_agreement'])}; {fdiff(e[sk])}")
                    S.append(f"| {g} | " + " | ".join(cells) + " |")
                S.append("")
    (OUT / "summary.md").write_text("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
