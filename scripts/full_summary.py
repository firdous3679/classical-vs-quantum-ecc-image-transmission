"""Full experiments: analysis. Configuration and statistics frozen in IMPLEMENTATION_LOG.md and DECISIONS.md D47-D50.

Reads outputs/full/<dataset>_test.npz (scripts/full_run.py). Everything is computed separately for each evaluator
(the second evaluator is reported whatever it shows, rule 1).
- Class-balanced agreement (reference label = that evaluator's label on the error-free JPEG-75 image), agreement on
  the images of each ground-truth class, plain agreement, AUC (macro for 3 classes) on received images.
- Bootstrap over images (2000, seed 12345; runs averaged inside each image), the same resamples for every setting.
- McNemar's exact test on one outcome per image: agrees in a strict majority of runs (>= 11 of 20).
- Primary point gamma = 0.12, rho = 0.25, weight rule, main pipeline: Grad-CAM vs variance, shuffle, fixed map.

Usage: python scripts/full_summary.py [--datasets pneumoniamnist brisc3] [--suffix _smoke] [--from-json]
Writes results/full/<dataset>_{summary.json, tables.md, checksum.md, quality.md}, results/full/report.md,
figures/full_<dataset>_agreement.png, figures/full_<dataset>_block_fate.png
"""
import argparse
import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from qmit.utils import OUTPUTS, RESULTS, ROOT, run_metadata, save_json

sp = importlib.util.spec_from_file_location("s7", ROOT / "scripts" / "stage7_summary.py")
s7 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s7)
Stats, ci, psnr = s7.Stats, s7.ci, s7.psnr
OUT = RESULTS / "full"
PRIMARY = (0.12, 0.25)
EV_NAME = {0: "DenseNet-121", 1: "EfficientNet-B0"}


def f3(e):
    return f"{e['value']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"


def fd(e):
    return f"{e['value']:+.3f} [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}]"


def fr(x):
    return "–" if x is None else f"{x:.4f}"


def analyse(d):
    classes = [str(c) for c in d["classes"]]
    K, y = len(classes), d["y"]
    gammas, rhos = [float(g) for g in d["gammas"]], [float(r) for r in d["rhos"]]
    sets = [str(s) for s in d["settings"]]
    n, R, nb = len(y), int(d["runs"]), int(d["n_blocks"])
    maj = R // 2 + 1
    st = Stats(n, K)
    res = {"meta": run_metadata(), "simulation_git_commit": str(d["git_commit"]), "dataset": str(d["dataset"]),
           "split": str(d["split"]), "classes": classes, "n_images": n, "runs": R, "blocks_per_image": nb,
           "gammas": gammas, "rhos": rhos, "settings": sets, "primary": {"gamma": PRIMARY[0], "rho": PRIMARY[1]},
           "ground_truth_counts": {c: int((y == k).sum()) for k, c in enumerate(classes)},
           "pillow_equal": int(d["pillow_equal"]), "check_stage4": str(d["check_stage4"]),
           "P_L": d["P_L"].tolist(), "evaluators": {}, "blocks": {}}
    # evaluator-independent: block fates, budgets, quality
    C = d["counts"].astype(np.int64)
    Q = d["quality"]
    for gi, g in enumerate(gammas):
        for si, s in enumerate(sets):
            c = C[:, gi, :, si]
            tot = nb * R
            share = lambda k: st.wmean(c[..., k].sum(1) / tot, np.ones(n, bool))
            intact_payload = tot * n - c[..., 3].sum()
            q = Q[:, gi, :, si]
            res["blocks"][f"gamma={g}/{s}"] = {
                "share_intact": ci(*share(0)), "share_concealed": ci(*share(1)), "share_silent": ci(*share(2)),
                "false_alarm_rate": float(c[..., 5].sum() / intact_payload) if s.startswith("checksum") and intact_payload else None,
                "missed_damage_rate": float(c[..., 6].sum() / c[..., 3].sum()) if s.startswith("checksum") and c[..., 3].sum() else None,
                "protected_blocks_mean": float(np.unpackbits(d["masks_packed"][gi, si], axis=-1)[:, :nb].sum(1).mean()),
                "qubits_used_mean": float(d["qubits_used"][gi, si].mean()),
                "psnr_vs_jpeg_median": ci(*st.median(psnr(q[..., 0].mean(1)))),
                "psnr_vs_original_median": ci(*st.median(psnr(q[..., 1].mean(1)))),
                "ssim_vs_jpeg": ci(*st.wmean(q[..., 2].mean(1), np.ones(n, bool))),
                "ssim_vs_original": ci(*st.wmean(q[..., 3].mean(1), np.ones(n, bool)))}
    y_all = y
    views = d["views"] if "views" in d.files else np.array([])
    rsna = str(d["dataset"]) == "rsna"
    PROB = d["prob"]

    def evaluate(e, ev, m):
        """All evaluator results on the images in boolean mask m (bootstrap over those images)."""
        if True:
            y = y_all[m]
            n = int(m.sum())
            st = Stats(n, K)
            ref = d["ref_prob"][e][m].argmax(1)
            Pe = PROB[e][m]                       # decompressed once (npz access re-reads the file)
            present = [c for c in range(K) if (ref == c).any()]
            flat_pred = d["flat_prob"][e].argmax(1)
            floor_cb = max(np.mean([float(fp == c) for c in present]) for fp in flat_pred)
            E = {"run": str(ev), "name": EV_NAME[e], "reference_counts": {classes[k]: int((ref == k).sum()) for k in range(K)},
                 "clean_accuracy": float((ref == y).mean()), "clean_auc": ci(*st.auc(d["ref_prob"][e][m][None], y)), "n_images": n,
                 "flat_floor": {"predicted": [classes[k] for k in flat_pred], "class_balanced": float(floor_cb)},
                 "results": {}, "differences": {}, "mcnemar": {}}
            boots, majority, calls = {}, {}, {}
            for gi, g in enumerate(gammas):
                for si, s in enumerate(sets):
                    P = Pe[:, gi, :, si]                                               # (n, R, K)
                    agree_runs = P.argmax(-1) == ref[:, None]
                    agree = agree_runs.mean(1)
                    pc = {c: st.wmean(agree, ref == c) for c in present}
                    cb = (np.mean([v[0] for v in pc.values()]), np.nanmean([v[1] for v in pc.values()], 0))
                    r = {"class_balanced_agreement": ci(*cb), "agreement_plain": ci(*st.wmean(agree, np.ones(n, bool))),
                         "auc": ci(*st.auc(P.transpose(1, 0, 2), y)),
                         "majority_agree_share": float((agree_runs.sum(1) >= maj).mean())}
                    for k, c in enumerate(classes):
                        r[f"agreement_{c}_images"] = ci(*st.wmean(agree, y == k))
                    if rsna:     # opacity call rate on ground-truth opacity images; false-call rate on the others
                        call = (P.argmax(-1) == 1).mean(1)
                        calls[f"gamma={g}/{s}"] = st.wmean(call, y == 1)
                        r["opacity_call_rate"] = ci(*calls[f"gamma={g}/{s}"])
                        r["false_call_rate"] = ci(*st.wmean(call, y == 0))
                    key = f"gamma={g}/{s}"
                    E["results"][key] = r
                    boots[key] = cb
                    majority[key] = agree_runs.sum(1) >= maj
            # paired differences and McNemar (one outcome per image)
            srcs = ["variance", "fixedmap", "gradcam"] + (["lesion"] if any("lesion/" in s for s in sets) else [])
            for g in gammas:
                for rho in rhos:
                    for rule in ("weight", "gain"):
                        gc = f"gamma={g}/main|gradcam/{rule}@{rho}"
                        for other in [f"main|variance/{rule}@{rho}", f"main|shuffle@{rho}", f"main|fixedmap/{rule}@{rho}",
                                      "main|none"] + ([f"main|lesion/{rule}@{rho}"] if "lesion" in srcs else []):
                            o = f"gamma={g}/{other}"
                            E["differences"][f"{gc} - {other}"] = ci(boots[gc][0] - boots[o][0], boots[gc][1] - boots[o][1])
                            a_, b_ = majority[gc], majority[o]
                            x1, x2 = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
                            E["mcnemar"][f"{gc} vs {other}"] = {"gradcam_only": x1, "other_only": x2,
                                                                 "p_exact": float(binomtest(min(x1, x2), x1 + x2, 0.5).pvalue) if x1 + x2 else 1.0}
                    for src in srcs:
                        a_k, b_k = f"gamma={g}/main|{src}/gain@{rho}", f"gamma={g}/main|{src}/weight@{rho}"
                        E["differences"][f"{a_k} - {src}/weight@{rho}"] = ci(boots[a_k][0] - boots[b_k][0], boots[a_k][1] - boots[b_k][1])
                if f"gamma={g}/checksum|gradcam/weight@0.25" in boots:
                    for s in ["none", "full", "shuffle@0.25", "variance/weight@0.25", "fixedmap/weight@0.25", "gradcam/weight@0.25"]:
                        a_k, b_k = f"gamma={g}/checksum|{s}", f"gamma={g}/main|{s}"
                        E["differences"][f"{a_k} - main|{s}"] = ci(boots[a_k][0] - boots[b_k][0], boots[a_k][1] - boots[b_k][1])
            if rsna:
                E["clean_opacity_call_rate"] = ci(*st.wmean((ref == 1).astype(float), y == 1))
                E["call_rate_differences"] = {}
                for g in gammas:
                    for rho in rhos:
                        gc = f"gamma={g}/main|gradcam/weight@{rho}"
                        for other in [f"main|variance/weight@{rho}", f"main|shuffle@{rho}", f"main|fixedmap/weight@{rho}",
                                      f"main|lesion/weight@{rho}", "main|none"]:
                            o = f"gamma={g}/{other}"
                            E["call_rate_differences"][f"{gc} - {other}"] = ci(calls[gc][0] - calls[o][0], calls[gc][1] - calls[o][1])
                    for s in ["none", "full", "shuffle@0.25", "variance/weight@0.25", "fixedmap/weight@0.25", "gradcam/weight@0.25"]:
                        a_k, b_k = f"gamma={g}/checksum|{s}", f"gamma={g}/main|{s}"
                        if a_k in calls:
                            E["call_rate_differences"][f"{a_k} - main|{s}"] = ci(calls[a_k][0] - calls[b_k][0], calls[a_k][1] - calls[b_k][1])
            # primary point
            g, rho = PRIMARY
            if g in gammas:
                gc = f"gamma={g}/main|gradcam/weight@{rho}"
                prim = {"gradcam": E["results"][gc]["class_balanced_agreement"], "comparisons": {}}
                for name, other in [("variance", f"main|variance/weight@{rho}"), ("shuffle", f"main|shuffle@{rho}"),
                                    ("fixed map", f"main|fixedmap/weight@{rho}")]:
                    dd = E["differences"][f"{gc} - {other}"]
                    prim["comparisons"][name] = {"other": E["results"][f"gamma={g}/{other}"]["class_balanced_agreement"],
                                                 "difference": dd, "holds": bool(dd["ci95_low"] > 0),
                                                 "mcnemar": E["mcnemar"][f"{gc} vs {other}"]}
                prim["none"] = E["results"][f"gamma={g}/main|none"]["class_balanced_agreement"]
                prim["full"] = E["results"][f"gamma={g}/main|full"]["class_balanced_agreement"]
                if "lesion" in srcs and not rsna:     # RSNA: expert region reported on opacity images (call rate)
                    prim["lesion"] = E["results"][f"gamma={g}/main|lesion/weight@{rho}"]["class_balanced_agreement"]
                prim["per_class"] = {c: E["results"][gc][f"agreement_{c}_images"] for c in classes}
                E["primary"] = prim
            return E

    for e, ev in enumerate(d["evaluators"]):
        E = evaluate(e, ev, np.ones(n, bool))
        if len(views):            # RSNA: every result also for AP only and PA only (Stage 6b rule)
            E["by_view"] = {v: evaluate(e, ev, views == v) for v in ("AP", "PA")}
        res["evaluators"][str(e)] = E
    if len(views):
        res["view_counts"] = {v: {"images": int((views == v).sum()), "opacity": int(((views == v) & (y == 1)).sum())}
                              for v in ("AP", "PA")}
    return res


ORDER = ["none", "shuffle", "variance/weight", "fixedmap/weight", "gradcam/weight", "lesion/weight",
         "variance/gain", "fixedmap/gain", "gradcam/gain", "lesion/gain", "full"]
# Display names (D51): the tumour-mask scheme ("lesion" in setting names) is shown as the expert-region reference.
DISPLAY = {"lesion/weight": "expert-region reference/weight", "lesion/gain": "expert-region reference/gain"}


def show(s):
    return DISPLAY.get(s, s)


def sname(s, rho, pipe="main"):
    return f"{pipe}|{s}" if s in ("none", "full") else f"{pipe}|{s}@{rho}"


def tables(res):
    classes = res["classes"]
    L = [f"# Full experiments: {res['dataset']} test set, main pipeline\n",
         f"Generated by `python scripts/full_summary.py`. {res['n_images']} test images {res['ground_truth_counts']}, "
         f"{res['runs']} runs. Estimate [95% bootstrap CI over images]. Class-balanced agreement uses each evaluator's "
         "reference label; the per-class columns use the ground truth. Main rule = weight; gain = comparison. "
         "None and full do not depend on rho.\n"]
    for e, E in res["evaluators"].items():
        L.append(f"## Evaluator: {E['name']} (`{E['run']}`); flat-image floor {E['flat_floor']['class_balanced']:.3f}\n")
        for rho in res["rhos"]:
            L += [f"### rho = {rho}\n", "| gamma | Scheme | Class-balanced agreement | " + " | ".join(f"{c} images" for c in classes)
                  + " | AUC | Intact | Concealed | Silent | Protected blocks |", "|---|---|---|" + "---|" * len(classes) + "---|---|---|---|---|"]
            for g in res["gammas"]:
                for s in ORDER:
                    k = f"gamma={g}/{sname(s, rho)}"
                    if k not in E["results"]:
                        continue
                    r, b = E["results"][k], res["blocks"][k]
                    L.append(f"| {g:g} | {show(s)} | {f3(r['class_balanced_agreement'])} | " +
                             " | ".join(f3(r[f'agreement_{c}_images']) for c in classes) +
                             f" | {r['auc']['value']:.3f} | {b['share_intact']['value']:.3f} | {b['share_concealed']['value']:.3f} | "
                             f"{b['share_silent']['value']:.3f} | {b['protected_blocks_mean']:.1f} |")
            L.append("")
    return L


def views_tables(res):
    """RSNA: all images, AP only, PA only; class-balanced agreement, opacity call rate (ground-truth opacity images),
    false-call rate (no-opacity images). The expert-region reference is read on opacity images (call rate)."""
    vc = res["view_counts"]
    L = [f"# Full experiments: {res['dataset']} test set by view, with the opacity call rate\n",
         "Generated by `python scripts/full_summary.py`. Every result for all images, AP only and PA only (images resampled "
         "within the view). Opacity call rate = share of runs the evaluator calls opacity, on ground-truth opacity images; "
         "false-call rate = the same on no-opacity images. The expert-region reference (opacity boxes) has no region on "
         "no-opacity images, so it is read through the opacity call rate only. Estimate [95% bootstrap CI].\n",
         f"Images: all {res['n_images']} ({res['ground_truth_counts']}); AP {vc['AP']['images']} ({vc['AP']['opacity']} opacity); "
         f"PA {vc['PA']['images']} ({vc['PA']['opacity']} opacity).\n"]
    g0, r0 = PRIMARY
    order = ["none", "shuffle", "variance/weight", "fixedmap/weight", "gradcam/weight", "lesion/weight", "variance/gain",
             "fixedmap/gain", "gradcam/gain", "lesion/gain", "full"]
    for e, E in res["evaluators"].items():
        subs = [("all images", E), ("AP", E["by_view"]["AP"]), ("PA", E["by_view"]["PA"])]
        L.append(f"## Evaluator: {E['name']} (`{E['run']}`)\n")
        L += ["### Clean images\n", "| Subset | n | Clean accuracy | Clean AUC | Clean opacity call rate |", "|---|---|---|---|---|"]
        for nm, X in subs:
            L.append(f"| {nm} | {X['n_images']} | {X['clean_accuracy']:.3f} | {f3(X['clean_auc'])} | {f3(X['clean_opacity_call_rate'])} |")
        L += [f"\n### Primary point (gamma = {g0}, rho = {r0})\n",
              "| Subset | Scheme | Class-balanced agreement | Opacity call rate | False-call rate | AUC |", "|---|---|---|---|---|---|"]
        for nm, X in subs:
            for sc in order:
                k = f"gamma={g0}/{sname(sc, r0)}"
                r = X["results"][k]
                cb = "–" if sc.startswith("lesion") else f3(r["class_balanced_agreement"])
                L.append(f"| {nm} | {show(sc)} | {cb} | {f3(r['opacity_call_rate'])} | {f3(r['false_call_rate'])} | {f3(r['auc'])} |")
        L += [f"\n### Primary comparisons by view (Grad-CAM minus other, weight rule, gamma = {g0}, rho = {r0})\n",
              "| Subset | Comparison | Class-balanced agreement | McNemar (Grad-CAM only / other only, p) | Opacity call rate |",
              "|---|---|---|---|---|"]
        gc = f"gamma={g0}/main|gradcam/weight@{r0}"
        for nm, X in subs:
            for lab, o in [("variance", f"main|variance/weight@{r0}"), ("shuffle", f"main|shuffle@{r0}"),
                           ("fixed map", f"main|fixedmap/weight@{r0}"), ("expert-region reference", f"main|lesion/weight@{r0}"),
                           ("none", "main|none")]:
                cbd = "–" if "lesion" in o else fd(X["differences"][f"{gc} - {o}"])
                m = X["mcnemar"][f"{gc} vs {o}"]
                mc = "–" if "lesion" in o else f"{m['gradcam_only']}/{m['other_only']}, p = {m['p_exact']:.2g}"
                L.append(f"| {nm} | − {lab} | {cbd} | {mc} | {fd(X['call_rate_differences'][f'{gc} - {o}'])} |")
        for nm, X in subs:
            L += [f"\n### {nm}: class-balanced agreement / opacity call rate, weight rule\n",
                  "| gamma | rho | none | shuffle | variance | fixed map | Grad-CAM | expert-region ref. (call rate) | full |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for rho in res["rhos"]:
                for g in res["gammas"]:
                    cell = lambda sc: X["results"][f"gamma={g}/{sname(sc, rho)}"]
                    vals = [f"{cell(sc)['class_balanced_agreement']['value']:.3f} / {cell(sc)['opacity_call_rate']['value']:.3f}"
                            for sc in ["none", "shuffle", "variance/weight", "fixedmap/weight", "gradcam/weight"]]
                    vals.append(f"{cell('lesion/weight')['opacity_call_rate']['value']:.3f}")
                    vals.append(f"{cell('full')['class_balanced_agreement']['value']:.3f} / {cell('full')['opacity_call_rate']['value']:.3f}")
                    L.append(f"| {g:g} | {rho:g} | " + " | ".join(vals) + " |")
        L.append("")
    return L


def checksum_tables(res):
    L = [f"# Full experiments: {res['dataset']} test set, checksum variant (negative finding, D48)\n",
         "Generated by `python scripts/full_summary.py`. rho = 0.25, weight rule. CRC-16 on the quantum channel; its 16 "
         "qubits per block are paid from the budget. Difference = checksum minus main pipeline, paired [95% CI].\n"]
    for e, E in res["evaluators"].items():
        L += [f"## Evaluator: {E['name']}\n", "| gamma | Scheme | Main | Checksum | Checksum − main | Silent (main / checksum) | "
              "Concealed (main / checksum) | False alarm | Missed damage |", "|---|---|---|---|---|---|---|---|---|"]
        for g in res["gammas"]:
            for s in ["none", "shuffle", "variance/weight", "fixedmap/weight", "gradcam/weight", "full"]:
                km, kc = f"gamma={g}/{sname(s, 0.25)}", f"gamma={g}/{sname(s, 0.25, 'checksum')}"
                bm, bc = res["blocks"][km], res["blocks"][kc]
                L.append(f"| {g:g} | {s} | {f3(E['results'][km]['class_balanced_agreement'])} | "
                         f"{f3(E['results'][kc]['class_balanced_agreement'])} | {fd(E['differences'][f'{kc} - {sname(s, 0.25)}'])} | "
                         f"{bm['share_silent']['value']:.3f} / {bc['share_silent']['value']:.3f} | "
                         f"{bm['share_concealed']['value']:.3f} / {bc['share_concealed']['value']:.3f} | "
                         f"{fr(bc['false_alarm_rate'])} | {fr(bc['missed_damage_rate'])} |")
        L.append("")
    return L


def quality_tables(res):
    L = [f"# Full experiments: {res['dataset']} test set, image quality\n",
         "Generated by `python scripts/full_summary.py`. PSNR: median over images (MSE averaged over runs). SSIM: mean. "
         "Against the clean JPEG-75 decode and against the original. Main pipeline.\n"]
    for rho in res["rhos"]:
        L += [f"## rho = {rho}\n", "| gamma | Scheme | PSNR vs JPEG (dB) | PSNR vs original (dB) | SSIM vs JPEG | SSIM vs original |",
              "|---|---|---|---|---|---|"]
        for g in res["gammas"]:
            for s in ORDER:
                k = f"gamma={g}/{sname(s, rho)}"
                if k not in res["blocks"]:
                    continue
                b = res["blocks"][k]
                pv = lambda x: "inf" if np.isinf(x["value"]) else f"{x['value']:.1f}"
                L.append(f"| {g:g} | {show(s)} | {pv(b['psnr_vs_jpeg_median'])} | {pv(b['psnr_vs_original_median'])} | "
                         f"{b['ssim_vs_jpeg']['value']:.3f} | {b['ssim_vs_original']['value']:.3f} |")
        L.append("")
    return L


def figures(res, sfx):
    ds, G = res["dataset"], res["gammas"]
    col = {"none": "#888888", "shuffle": "#bbbbbb", "variance/weight": "#d9822b", "fixedmap/weight": "#3aa655",
           "gradcam/weight": "#2a6fdb", "lesion/weight": "#8e44ad", "full": "#000000"}
    evs = list(res["evaluators"].values())
    fig, ax = plt.subplots(len(evs), len(res["rhos"]), figsize=(4.2 * len(res["rhos"]), 3.6 * len(evs)), sharey=True,
                           squeeze=False)
    for r_, E in enumerate(evs):
        for c_, rho in enumerate(res["rhos"]):
            a = ax[r_, c_]
            for s in col:
                k0 = f"gamma={G[0]}/{sname(s, rho)}"
                if k0 not in E["results"] or (s == "lesion/weight" and "view_counts" in res):   # RSNA: expert region via call rate
                    continue
                Es = [E["results"][f"gamma={g}/{sname(s, rho)}"]["class_balanced_agreement"] for g in G]
                v = np.array([x["value"] for x in Es])
                a.plot(G, v, marker="o", ms=3, color=col[s], label=show(s), lw=1.8 if s == "gradcam/weight" else 1.1)
                if s in ("gradcam/weight", "variance/weight", "fixedmap/weight", "none"):
                    a.fill_between(G, [x["ci95_low"] for x in Es], [x["ci95_high"] for x in Es], color=col[s], alpha=0.12)
            a.axhline(E["flat_floor"]["class_balanced"], color="#c0392b", lw=1, ls=":", label="flat-image floor")
            if rho == PRIMARY[1]:
                a.axvline(PRIMARY[0], color="#444", lw=0.8, ls="--")
            a.set_xscale("log"); a.set_xticks(G); a.set_xticklabels([f"{g:g}" for g in G], fontsize=7)
            a.set_title(f"{E['name']}, rho = {rho}", fontsize=9); a.grid(alpha=0.3)
            if r_ == len(evs) - 1:
                a.set_xlabel("gamma")
        ax[r_, 0].set_ylabel("Class-balanced agreement")
    ax[0, -1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"{ds} test set ({res['n_images']} images, {res['runs']} runs), weight rule, main pipeline; "
                 "shaded = 95% CI; dashed line = primary point", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / f"full_{ds}_agreement{sfx}.png", dpi=140)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    g, rho = PRIMARY
    names = [s for s in ["none", "shuffle", "variance/weight", "fixedmap/weight", "gradcam/weight", "lesion/weight", "full"]
             if f"gamma={g}/{sname(s, rho)}" in res["blocks"]]
    for k, pipe in enumerate(["main", "checksum"]):
        nm = [s for s in names if f"gamma={g}/{sname(s, rho, pipe)}" in res["blocks"]]
        bottom = np.zeros(len(nm))
        for part, c in [("share_intact", "#3aa655"), ("share_concealed", "#f1c40f"), ("share_silent", "#c0392b")]:
            v = np.array([res["blocks"][f"gamma={g}/{sname(s, rho, pipe)}"][part]["value"] for s in nm])
            ax[k].bar([show(s).replace("region reference/", "region\nreference/") for s in nm], v, bottom=bottom, color=c, label=part.replace("share_", "")); bottom += v
        ax[k].set_title(f"{ds}, {pipe} pipeline, gamma = {g}, rho = {rho}", fontsize=9)
        ax[k].tick_params(axis="x", labelsize=7, rotation=25)
    ax[0].set_ylabel("Share of blocks"); ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / f"full_{ds}_block_fate{sfx}.png", dpi=140)


def report(all_res):
    L = ["# Full experiments: report\n",
         "Generated by `python scripts/full_summary.py`. Test sets; [[144,12,12]] code with BP+OSD codeword pools; "
         "weight rule (main) and gain rule (comparison); main pipeline = syntax-only detection + edge interpolation. "
         "Estimate [95% bootstrap CI over images]; McNemar on one outcome per image (agrees in >= 11 of 20 runs).\n",
         f"## Primary point: gamma = {PRIMARY[0]}, rho = {PRIMARY[1]}, weight rule, class-balanced agreement\n",
         "| Dataset | Evaluator | Grad-CAM | Variance | Shuffle | Fixed map | Expert-region reference | None | Full |", "|---|---|---|---|---|---|---|---|---|"]
    for res in all_res:
        for E in res["evaluators"].values():
            p = E["primary"]; cmp = p["comparisons"]
            L.append(f"| {res['dataset']} | {E['name']} | {f3(p['gradcam'])} | {f3(cmp['variance']['other'])} | "
                     f"{f3(cmp['shuffle']['other'])} | {f3(cmp['fixed map']['other'])} | "
                     f"{f3(p['lesion']) if 'lesion' in p else '–'} | {f3(p['none'])} | {f3(p['full'])} |")
    L += ["\n**Primary comparisons (Grad-CAM minus the other scheme, paired; holds = CI above zero):**\n",
          "| Dataset | Evaluator | − variance | − shuffle | − fixed map | McNemar (images: Grad-CAM only / other only, p) |",
          "|---|---|---|---|---|---|"]
    for res in all_res:
        for E in res["evaluators"].values():
            cmp = E["primary"]["comparisons"]
            cell = lambda k: f"{fd(cmp[k]['difference'])} {'holds' if cmp[k]['holds'] else 'does not hold'}"
            mc = "; ".join(f"{k}: {cmp[k]['mcnemar']['gradcam_only']}/{cmp[k]['mcnemar']['other_only']}, "
                           f"p={cmp[k]['mcnemar']['p_exact']:.2g}" for k in cmp)
            L.append(f"| {res['dataset']} | {E['name']} | {cell('variance')} | {cell('shuffle')} | {cell('fixed map')} | {mc} |")
    L += ["\n**Per-class agreement at the primary point (Grad-CAM, weight rule; ground-truth classes):**\n"]
    for res in all_res:
        for E in res["evaluators"].values():
            L.append(f"- {res['dataset']}, {E['name']}: " + "; ".join(f"{c} {f3(v)}" for c, v in E["primary"]["per_class"].items()))
    L += ["\n## Clean-image reference\n", "| Dataset | Evaluator | Clean accuracy | Clean AUC | Flat-image floor (class-balanced) |",
          "|---|---|---|---|---|"]
    for res in all_res:
        for E in res["evaluators"].values():
            L.append(f"| {res['dataset']} | {E['name']} | {E['clean_accuracy']:.3f} | {f3(E['clean_auc'])} | "
                     f"{E['flat_floor']['class_balanced']:.3f} |")
    L.append("\nFull tables: `<dataset>_tables.md`, `<dataset>_checksum.md`, `<dataset>_quality.md`; figures "
             "`figures/full_<dataset>_agreement.png`, `figures/full_<dataset>_block_fate.png`.")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pneumoniamnist", "brisc3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--from-json", action="store_true",
                    help="re-render tables, report and figures from results/full/<tag>_summary.json (no recomputation)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    all_res = []
    for ds in a.datasets:
        tag = f"{ds}_{a.split}{a.suffix}" if a.split != "test" else f"{ds}{a.suffix}"
        if a.from_json:
            res = json.loads((OUT / f"{tag}_summary.json").read_text())
        else:
            res = analyse(np.load(OUTPUTS / "full" / f"{ds}_{a.split}{a.suffix}.npz"))
            save_json(res, OUT / f"{tag}_summary.json")
        all_res.append(res)
        (OUT / f"{tag}_tables.md").write_text("\n".join(tables(res)) + "\n")
        (OUT / f"{tag}_checksum.md").write_text("\n".join(checksum_tables(res)) + "\n")
        (OUT / f"{tag}_quality.md").write_text("\n".join(quality_tables(res)) + "\n")
        if "view_counts" in res:
            (OUT / f"{tag}_views.md").write_text("\n".join(views_tables(res)) + "\n")
        figures(res, a.suffix if a.split == "test" else f"_{a.split}{a.suffix}")
    rep = report(all_res) if all("primary" in E for r in all_res for E in r["evaluators"].values()) else ["(no primary point in these files)"]
    name = "report" if (a.split == "test" and not a.suffix) else f"report_{a.split}{a.suffix}"
    (OUT / f"{name}.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
