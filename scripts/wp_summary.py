"""Moving-region work package: analysis of Experiment A (segmentation) and Experiment B (damage map).
Rules fixed in IMPLEMENTATION_LOG.md before running (decision rules A and B; checks A1-A4). Validation images only.

Statistics as before: each image's value = mean over its 20 runs; 95% CI by bootstrap over images (2000 resamples,
seed 12345), the same resamples for every setting, so differences are paired.

Usage: python scripts/wp_summary.py [--suffix _smoke]
Writes results/wp_moving_region/{report.md, segA.md, damageB_<dataset>.md, summary.json}
"""
import argparse
import importlib.util
import json

import numpy as np
from scipy.stats import binomtest, spearmanr

from qmit.selection import qubit_cost
from qmit.utils import OUTPUTS, RESULTS, ROOT, run_metadata, save_json

sp = importlib.util.spec_from_file_location("s7", ROOT / "scripts" / "stage7_summary.py")
s7 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s7)
Stats, ci = s7.Stats, s7.ci
OUT = RESULTS / "wp_moving_region"
DEC = (0.12, 0.25)
GAP = 0.05
NAMES = {"none": "none", "full": "full", "shuffle": "shuffle", "variance": "variance", "fixedmap": "fixed map",
         "unet": "U-Net map", "expert": "expert mask (reference)", "gradcam": "Grad-CAM", "damage": "damage map"}


def f3(e):
    return f"{e['value']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"


def fd(e):
    return f"{e['value']:+.3f} [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}]"


def key(s, rho):
    return s if s in ("none", "full") else (f"{s}@{rho}" if s == "shuffle" else f"{s}/weight@{rho}")


def nice(s):
    return NAMES[s.split("/")[0].split("@")[0]]


def checks(d, nb, gammas, sets, metric_full_none):
    used, budget, cnt = d["qubits_used"], d["budget"], d["counts"].astype(np.int64)
    C = {"A1 error-free decode = Pillow for every image": int(d["pillow_equal"]) == len(d["val_index"]),
         "A2 no setting exceeds its budget": bool(all((used[si] <= budget[si] + 1e-9).all()
                                                       for si, s in enumerate(sets) if "@" in s)),
         "A3 intact + concealed + silent = blocks per image": bool((cnt.sum(-1) == nb).all()),
         "A4 full protection >= no protection at every gamma": bool(metric_full_none)}
    return C


# ------------------------------------------------------------------ Experiment A
def analyse_A(sfx):
    d = np.load(OUTPUTS / "wp_moving_region" / f"segA_pilot{sfx}.npz")
    sets, gammas, rhos = [str(s) for s in d["settings"]], [float(g) for g in d["gammas"]], [float(r) for r in d["rhos"]]
    n, nb, R = len(d["val_index"]), int(d["n_blocks"]), int(d["runs"])
    y, classes = d["y"], [str(c) for c in d["classes"]]
    st = Stats(n, len(classes))
    allm = np.ones(n, bool)
    si = {s: i for i, s in enumerate(sets)}
    res = {"git_commit": str(d["git_commit"]), "n_images": n, "runs": R, "gammas": gammas, "rhos": rhos,
           "sender": str(d["sender"]), "sender_epoch": int(d["sender_epoch"]), "evaluator": str(d["evaluator"]),
           "evaluator_epoch": int(d["evaluator_epoch"]), "clean_quality": json.loads(str(d["clean_quality"])),
           "results": {}, "differences": {}}
    boots = {}
    for gi, g in enumerate(gammas):
        for s in sets:
            k = f"gamma={g}/{s}"
            r = {}
            for met in ("dice_clean", "dice_expert"):
                v = d[met][:, gi, :, si[s]].mean(1)
                b = st.wmean(v, allm)
                boots[(k, met)] = b
                r[met] = ci(*b)
                r[met + "_per_class"] = {c: ci(*st.wmean(v, y == c_)) for c_, c in enumerate(classes)}
            c = d["counts"][:, gi, :, si[s]].astype(float) / nb
            r["intact"], r["concealed"], r["silent"] = (float(c[..., j].mean()) for j in range(3))
            res["results"][k] = r
    full_none = all(res["results"][f"gamma={g}/full"]["dice_clean"]["value"] >= res["results"][f"gamma={g}/none"]["dice_clean"]["value"]
                    for g in gammas)
    res["checks"] = checks(d, nb, gammas, sets, full_none)
    pairs = [("unet", "fixedmap"), ("unet", "variance"), ("unet", "shuffle"), ("unet", "expert"), ("expert", "fixedmap")]
    for g in gammas:
        for rho in rhos:
            for a_, b_ in pairs:
                for met in ("dice_clean", "dice_expert"):
                    ka, kb = f"gamma={g}/{key(a_, rho)}", f"gamma={g}/{key(b_, rho)}"
                    res["differences"][f"{ka} - {key(b_, rho)} | {met}"] = ci(boots[(ka, met)][0] - boots[(kb, met)][0],
                                                                              boots[(ka, met)][1] - boots[(kb, met)][1])
    g, rho = DEC
    dd = res["differences"][f"gamma={g}/{key('unet', rho)} - {key('fixedmap', rho)} | dice_clean"]
    res["decision"] = {"difference": dd, "ci_excludes_zero": dd["ci95_low"] > 0, "gap_at_least_0.05": dd["value"] >= GAP,
                       "passes": bool(dd["ci95_low"] > 0 and dd["value"] >= GAP)}
    # exploratory: share of expert-mask blocks each map protects at rho (weight rule masks do not depend on gamma)
    masks = np.unpackbits(d["masks_packed"], axis=-1)[..., :nb].astype(bool)            # (S, n, nb)
    lesion = d["weights_expert"].reshape(n, -1) > 0
    res["expert_block_capture"] = {key(s, rho): float(np.mean([(masks[si[key(s, rho)], i] & lesion[i]).sum() / lesion[i].sum()
                                                                for i in range(n)]))
                                   for rho in rhos for s in ("unet", "fixedmap", "variance", "shuffle", "expert")}
    res["clean_area"] = {"expert_px_median": float(np.median(d["expert_area"])),
                         "evaluator_clean_px_median": float(np.median(d["evaluator_clean_area"])),
                         "evaluator_clean_empty_images": int((d["evaluator_clean_area"] == 0).sum())}
    return res


def report_A(res):
    g0, r0 = DEC
    L = ["# Experiment A: BRISC tumour segmentation (pilot, 30 validation images)\n",
         f"Generated by `python scripts/wp_summary.py`. {res['n_images']} validation images (10 per class), {res['runs']} "
         f"runs, weight rule, main pipeline. Sender `{res['sender']}` (epoch {res['sender_epoch']}) builds the U-Net map; "
         f"evaluator `{res['evaluator']}` (epoch {res['evaluator_epoch']}) only judges. Dice vs clean = Dice between the "
         "evaluator's masks on the received and on the error-free JPEG-75 image (headline); Dice vs expert = against the "
         "expert mask (secondary). Estimate [95% bootstrap CI over images].\n",
         "## Machinery checks (fixed before running)\n", "| Check | Result |", "|---|---|"]
    L += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in res["checks"].items()]
    q = res["clean_quality"]
    L += ["\n## Clean-image quality (no channel)\n", "| Images | Sender U-Net Dice vs expert | Evaluator Dice vs expert |",
          "|---|---|---|"]
    for part, nm in (("selection", "selection (555 validation images)"), ("pilot", "pilot (30 validation images)")):
        if part in q:
            L.append(f"| {nm} | {q[part]['sender_dice_vs_expert']:.3f} | {q[part]['evaluator_dice_vs_expert']:.3f} |")
    L.append(f"\nMedian tumour size: expert {res['clean_area']['expert_px_median']:.0f} px, evaluator's clean mask "
             f"{res['clean_area']['evaluator_clean_px_median']:.0f} px (of 16,384); evaluator finds no tumour on "
             f"{res['clean_area']['evaluator_clean_empty_images']} of {res['n_images']} clean pilot images.\n")
    dec = res["decision"]
    L += [f"## Decision rule A (gamma = {g0}, rho = {r0}, Dice vs clean, U-Net map − fixed map)\n",
          f"Difference {fd(dec['difference'])}. CI lower bound above zero: {'yes' if dec['ci_excludes_zero'] else 'no'}. "
          f"Gap >= {GAP}: {'yes' if dec['gap_at_least_0.05'] else 'no'}. "
          f"**{'PASSES: the U-Net map beats the fixed map.' if dec['passes'] else 'DOES NOT PASS.'}**\n"]
    for rho in res["rhos"]:
        L += [f"## rho = {rho:g}\n", "| gamma | Scheme | Dice vs clean | Dice vs expert | Intact | Concealed | Silent |",
              "|---|---|---|---|---|---|---|"]
        for g in res["gammas"]:
            for s in ("none", "shuffle", "variance", "fixedmap", "unet", "expert", "full"):
                r = res["results"][f"gamma={g}/{key(s, rho)}"]
                L.append(f"| {g:g} | {nice(s)} | {f3(r['dice_clean'])} | {f3(r['dice_expert'])} | {r['intact']:.3f} | "
                         f"{r['concealed']:.3f} | {r['silent']:.3f} |")
        L.append("")
    L += ["## Paired differences, Dice vs clean (secondary except the decision point)\n",
          "| gamma | rho | U-Net − fixed map | U-Net − variance | U-Net − shuffle | U-Net − expert | expert − fixed map |",
          "|---|---|---|---|---|---|---|"]
    for rho in res["rhos"]:
        for g in res["gammas"]:
            cells = [fd(res["differences"][f"gamma={g}/{key(a_, rho)} - {key(b_, rho)} | dice_clean"])
                     for a_, b_ in [("unet", "fixedmap"), ("unet", "variance"), ("unet", "shuffle"), ("unet", "expert"),
                                    ("expert", "fixedmap")]]
            L.append(f"| {g:g} | {rho:g} | " + " | ".join(cells) + " |")
    L += ["\n## Paired differences, Dice vs expert (secondary)\n",
          "| gamma | rho | U-Net − fixed map | U-Net − variance | U-Net − shuffle | U-Net − expert | expert − fixed map |",
          "|---|---|---|---|---|---|---|"]
    for rho in res["rhos"]:
        for g in res["gammas"]:
            cells = [fd(res["differences"][f"gamma={g}/{key(a_, rho)} - {key(b_, rho)} | dice_expert"])
                     for a_, b_ in [("unet", "fixedmap"), ("unet", "variance"), ("unet", "shuffle"), ("unet", "expert"),
                                    ("expert", "fixedmap")]]
            L.append(f"| {g:g} | {rho:g} | " + " | ".join(cells) + " |")
    L += [f"\n## Per class at gamma = {g0}, rho = {r0} (Dice vs clean; secondary)\n",
          "| Scheme | " + " | ".join(res["results"][f"gamma={g0}/none"]["dice_clean_per_class"]) + " |",
          "|---|" + "---|" * 3]
    for s in ("none", "shuffle", "variance", "fixedmap", "unet", "expert", "full"):
        pc = res["results"][f"gamma={g0}/{key(s, r0)}"]["dice_clean_per_class"]
        L.append(f"| {nice(s)} | " + " | ".join(f3(v) for v in pc.values()) + " |")
    L += ["\n## Share of the expert-mask blocks each map protects (exploratory)\n", "| rho | " +
          " | ".join(nice(s) for s in ("unet", "fixedmap", "variance", "shuffle", "expert")) + " |", "|---|" + "---|" * 5]
    for rho in res["rhos"]:
        L.append(f"| {rho:g} | " + " | ".join(f"{res['expert_block_capture'][key(s, rho)]:.3f}"
                                             for s in ("unet", "fixedmap", "variance", "shuffle", "expert")) + " |")
    return L


# ------------------------------------------------------------------ Experiment B
def analyse_B(ds, sfx):
    d = np.load(OUTPUTS / "wp_moving_region" / f"damageB_{ds}{sfx}.npz")
    sets, gammas, rhos = [str(s) for s in d["settings"]], [float(g) for g in d["gammas"]], [float(r) for r in d["rhos"]]
    classes, y = [str(c) for c in d["classes"]], d["y"]
    n, nb, R, K = len(y), int(d["n_blocks"]), int(d["runs"]), len(classes)
    st = Stats(n, K)
    si = {s: i for i, s in enumerate(sets)}
    maj = R // 2 + 1
    res = {"dataset": ds, "git_commit": str(d["git_commit"]), "n_images": n, "runs": R, "gammas": gammas, "rhos": rhos,
           "classes": classes, "ground_truth_counts": {c: int((y == k).sum()) for k, c in enumerate(classes)},
           "compute": json.loads(str(d["compute"])), "p_ref": float(d["p_ref"]), "draws": int(d["draws"]),
           "evaluators": {}}
    # map description (exploratory)
    wd, wg = d["weights_damage"].reshape(n, -1), d["weights_gradcam"].reshape(n, -1)
    wf = np.asarray(d["weights_fixedmap"]).ravel()
    res["map_similarity"] = {"spearman_damage_gradcam_median": float(np.median([spearmanr(wd[i], wg[i])[0] for i in range(n)])),
                             "spearman_damage_fixedmap_median": float(np.median([spearmanr(wd[i], wf)[0] for i in range(n)])),
                             "spearman_gradcam_fixedmap_median": float(np.median([spearmanr(wg[i], wf)[0] for i in range(n)])),
                             "draws_with_no_flip_share": float((d["damage_nflip"] == 0).mean()),
                             "sender_clean_margin_median": float(np.median(d["sender_clean_margin"]))}
    full_none = True
    for e, ev in enumerate(d["evaluators"]):
        ref = d["ref_prob"][e].argmax(1)
        present = [c for c in range(K) if (ref == c).any()]
        E = {"run": str(ev), "clean_accuracy": float((ref == y).mean()), "results": {}, "differences": {}, "mcnemar": {}}
        boots, majority = {}, {}
        for gi, g in enumerate(gammas):
            for s in sets:
                ar = d["prob"][e][:, gi, :, si[s]].argmax(-1) == ref[:, None]
                agree = ar.mean(1)
                pc = {c: st.wmean(agree, ref == c) for c in present}
                cb = (np.mean([v[0] for v in pc.values()]), np.nanmean([v[1] for v in pc.values()], 0))
                k = f"gamma={g}/{s}"
                boots[k], majority[k] = cb, ar.sum(1) >= maj
                E["results"][k] = {"class_balanced_agreement": ci(*cb),
                                   "per_class_ground_truth": {classes[c]: ci(*st.wmean(agree, y == c)) for c in range(K)}}
        for g in gammas:
            if E["results"][f"gamma={g}/full"]["class_balanced_agreement"]["value"] < E["results"][f"gamma={g}/none"]["class_balanced_agreement"]["value"]:
                full_none = False
            for rho in rhos:
                for a_, b_ in [("damage", "fixedmap"), ("damage", "gradcam"), ("gradcam", "fixedmap"), ("damage", "shuffle"),
                               ("damage", "variance")]:
                    ka, kb = f"gamma={g}/{key(a_, rho)}", f"gamma={g}/{key(b_, rho)}"
                    E["differences"][f"{ka} - {key(b_, rho)}"] = ci(boots[ka][0] - boots[kb][0], boots[ka][1] - boots[kb][1])
                    x1, x2 = int((majority[ka] & ~majority[kb]).sum()), int((~majority[ka] & majority[kb]).sum())
                    E["mcnemar"][f"{ka} vs {key(b_, rho)}"] = {"a_only": x1, "b_only": x2, "p_exact": float(
                        binomtest(min(x1, x2), x1 + x2, 0.5).pvalue) if x1 + x2 else 1.0}
        g, rho = DEC
        dd = E["differences"][f"gamma={g}/{key('damage', rho)} - {key('fixedmap', rho)}"]
        E["decision"] = {"difference": dd, "ci_excludes_zero": dd["ci95_low"] > 0, "gap_at_least_0.05": dd["value"] >= GAP,
                         "passes": bool(dd["ci95_low"] > 0 and dd["value"] >= GAP),
                         "mcnemar": E["mcnemar"][f"gamma={g}/{key('damage', rho)} vs {key('fixedmap', rho)}"]}
        res["evaluators"][str(e)] = E
    res["checks"] = checks(d, nb, gammas, sets, full_none)
    res["decision"] = res["evaluators"]["0"]["decision"]           # DenseNet-121 decides (rule B)
    return res


def report_B(res):
    g0, r0 = DEC
    ds = {"pneumoniamnist": "PneumoniaMNIST", "brisc3": "BRISC"}[res["dataset"]]
    evn = {"0": "DenseNet-121", "1": "EfficientNet-B0"}
    L = [f"# Experiment B: damage-sensitivity map, {ds} (pilot, {res['n_images']} validation images)\n",
         f"Generated by `python scripts/wp_summary.py`. Ground truth {res['ground_truth_counts']}; {res['runs']} runs; weight "
         f"rule; main pipeline. Damage map: {res['draws']} draws per block at p_ref = {res['p_ref']:.4f}, weight = mean "
         "absolute change of the sender's logit margin (D59). Class-balanced agreement with each evaluator's clean label. "
         "Estimate [95% bootstrap CI over images].\n",
         "## Machinery checks (fixed before running)\n", "| Check | Result |", "|---|---|"]
    L += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in res["checks"].items()]
    L += [f"\n## Decision rule B (DenseNet-121, gamma = {g0}, rho = {r0}, damage map − fixed map)\n"]
    for e, E in res["evaluators"].items():
        dec = E["decision"]
        tag = "decision" if e == "0" else "reported, not the decision"
        L.append(f"- {evn[e]} ({tag}): {fd(dec['difference'])}; CI lower bound above zero: {'yes' if dec['ci_excludes_zero'] else 'no'}; "
                 f"gap >= {GAP}: {'yes' if dec['gap_at_least_0.05'] else 'no'}; McNemar {dec['mcnemar']['a_only']}/"
                 f"{dec['mcnemar']['b_only']} images, p = {dec['mcnemar']['p_exact']:.2g}. "
                 f"**{'PASSES' if dec['passes'] else 'DOES NOT PASS'}**")
    c = res["compute"]
    L += ["\n## Extra compute for the sender\n",
          f"- Damage map: {c['decodes_per_image']} image decodes and {c['sender_forward_passes_per_image']} sender forward "
          f"passes per image. Measured: {c['damage_decode_cpu_s_per_image_mean']:.1f} CPU-s of decoding and "
          f"{c['damage_sender_forward_s_per_image_mean']:.2f} s of sender forward passes ({c['device']}) per image; "
          f"{c['damage_wall_s_per_image_12_workers']:.1f} s wall time per image with 12 decoding processes.",
          f"- Grad-CAM: {c['gradcam_passes_per_image']}; {1000 * c['gradcam_s_per_image_batch1']:.1f} ms per image (batch of 1).",
          f"- Ratio (damage-map wall time / Grad-CAM time): about {c['damage_wall_s_per_image_12_workers'] / c['gradcam_s_per_image_batch1']:,.0f}x.",
          "\n## Map similarity (exploratory)\n",
          f"Median per-image Spearman correlation of block weights: damage vs Grad-CAM {res['map_similarity']['spearman_damage_gradcam_median']:.2f}; "
          f"damage vs fixed map {res['map_similarity']['spearman_damage_fixedmap_median']:.2f}; Grad-CAM vs fixed map "
          f"{res['map_similarity']['spearman_gradcam_fixedmap_median']:.2f}. Draws with no flipped bit: "
          f"{res['map_similarity']['draws_with_no_flip_share']:.3f}. Median sender clean margin "
          f"{res['map_similarity']['sender_clean_margin_median']:.1f}.\n"]
    for e, E in res["evaluators"].items():
        L.append(f"## Evaluator {evn[e]} (`{E['run']}`), clean accuracy {E['clean_accuracy']:.3f}\n")
        for rho in res["rhos"]:
            L += [f"### rho = {rho:g}\n", "| gamma | none | shuffle | variance | fixed map | Grad-CAM | damage map | full |",
                  "|---|---|---|---|---|---|---|---|"]
            for g in res["gammas"]:
                L.append(f"| {g:g} | " + " | ".join(f3(E["results"][f"gamma={g}/{key(s, rho)}"]["class_balanced_agreement"])
                                                    for s in ("none", "shuffle", "variance", "fixedmap", "gradcam", "damage", "full")) + " |")
            L.append("")
        L += ["### Paired differences\n", "| gamma | rho | damage − fixed map | damage − Grad-CAM | Grad-CAM − fixed map | damage − shuffle | damage − variance |",
              "|---|---|---|---|---|---|---|"]
        for rho in res["rhos"]:
            for g in res["gammas"]:
                L.append(f"| {g:g} | {rho:g} | " + " | ".join(fd(E["differences"][f"gamma={g}/{key(a_, rho)} - {key(b_, rho)}"])
                         for a_, b_ in [("damage", "fixedmap"), ("damage", "gradcam"), ("gradcam", "fixedmap"),
                                        ("damage", "shuffle"), ("damage", "variance")]) + " |")
        L += [f"\n### Per class at gamma = {g0}, rho = {r0} (ground truth)\n",
              "| Scheme | " + " | ".join(res["classes"]) + " |", "|---|" + "---|" * len(res["classes"])]
        for s in ("none", "fixedmap", "gradcam", "damage", "full"):
            pc = E["results"][f"gamma={g0}/{key(s, r0)}"]["per_class_ground_truth"]
            L.append(f"| {nice(s)} | " + " | ".join(f3(v) for v in pc.values()) + " |")
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--only", choices=["A", "B", "both"], default="both")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    allres = {"meta": run_metadata()}
    rep = ["# Moving-region work package: report (validation images only)\n",
           "Generated by `python scripts/wp_summary.py`. Decision rules fixed in IMPLEMENTATION_LOG.md before running.\n"]
    if a.only in ("A", "both"):
        A = analyse_A(a.suffix); allres["A"] = A
        (OUT / f"segA{a.suffix}.md").write_text("\n".join(report_A(A)) + "\n")
        dec = A["decision"]
        rep.append(f"- **Experiment A** (Dice vs clean, U-Net − fixed map, gamma 0.12, rho 0.25): {fd(dec['difference'])} → "
                   f"{'PASSES' if dec['passes'] else 'does not pass'}. Checks: "
                   f"{'all pass' if all(A['checks'].values()) else 'FAILURE ' + str(A['checks'])}.")
    if a.only in ("B", "both"):
        for ds in ("pneumoniamnist", "brisc3"):
            Bres = analyse_B(ds, a.suffix); allres[f"B_{ds}"] = Bres
            (OUT / f"damageB_{ds}{a.suffix}.md").write_text("\n".join(report_B(Bres)) + "\n")
            dec = Bres["decision"]
            rep.append(f"- **Experiment B, {ds}** (DenseNet-121, damage − fixed map, gamma 0.12, rho 0.25): "
                       f"{fd(dec['difference'])} → {'PASSES' if dec['passes'] else 'does not pass'}. Checks: "
                       f"{'all pass' if all(Bres['checks'].values()) else 'FAILURE ' + str(Bres['checks'])}.")
    save_json(allres, OUT / f"summary{a.suffix}.json")
    (OUT / f"report{a.suffix}.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
