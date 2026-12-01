"""Phase 4 pilot analysis. Rules fixed in IMPLEMENTATION_LOG.md (Phase 4) and DECISIONS.md D35-D46 before running.

Reads outputs/phase4/pilot_sim.npz (scripts/phase4_pilot.py).
Bootstrap: 2000 resamples of the 50 images, seed 12345, the same resamples for every scheme (paired differences).

Usage: python scripts/phase4_summary.py [--smoke]
Writes results/phase4/{pilot_report.md, tables_main.md, tables_checksum.md, quality.md, summary.json}
and figures/phase4_agreement.png, figures/phase4_per_class.png, figures/phase4_block_fate.png
"""
import argparse
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from qmit.utils import OUTPUTS, RESULTS, ROOT, run_metadata, save_json

sp = importlib.util.spec_from_file_location("s7", ROOT / "scripts" / "stage7_summary.py")
s7 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s7)
Stats, ci, psnr = s7.Stats, s7.ci, s7.psnr
OUT = RESULTS / "phase4"
CLASSES = ["normal", "pneumonia"]
SOURCES, RULES = ["gradcam", "variance", "random", "fixedmap"], ["gain", "weight"]
LABEL = "PILOT (50 validation images; [[144,12,12]] code, BP+OSD codeword pools)"


def f3(e):
    return f"{e['value']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"


def fr(x):
    return "–" if x is None else f"{x:.4f}"


def fd(e):
    return f"{e['value']:+.3f} [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}]"


def analyse(d):
    y, ref = d["y"], d["ref_prob"].argmax(1)
    gammas, rhos, schemes, pipes = [float(g) for g in d["gammas"]], [float(r) for r in d["rhos"]], \
        [str(s) for s in d["schemes"]], [str(p) for p in d["pipes"]]
    n, R = len(y), int(d["runs"])
    st = Stats(n, 2)
    present = [c for c in (0, 1) if (ref == c).any()]
    # flat-image floor: per level the evaluator's label; class-balanced floor = best over levels
    flat_pred = d["flat_prob"].argmax(1)
    floor_cb = max(np.mean([float(fp == c) for c in present]) for fp in flat_pred)
    res = {"label": LABEL, "meta": run_metadata(), "simulation_git_commit": str(d["git_commit"]), "n_images": n,
           "ground_truth_counts": {c: int((y == k).sum()) for k, c in enumerate(CLASSES)},
           "reference_counts": {c: int((ref == k).sum()) for k, c in enumerate(CLASSES)},
           "reference_differs_from_ground_truth": int((ref != y).sum()), "runs": R, "gammas": gammas, "rhos": rhos,
           "schemes": schemes, "pipes": pipes, "P_L": d["P_L"].tolist(),
           "flat_floor": {"levels": d["flat_levels"].tolist(), "predicted": [CLASSES[k] for k in flat_pred],
                          "class_balanced": float(floor_cb), "auc": 0.5},
           "fixed_map_8x8": np.round(d["fixed_map"], 4).tolist(), "results": {}}
    boots = {}
    for pi, pipe in enumerate(pipes):
        for gi, g in enumerate(gammas):
            for si, s in enumerate(schemes):
                P = d["prob"][:, gi, :, pi, si]                            # (n, R, 2)
                ag_runs = P.argmax(-1) == ref[:, None]                     # (n, R)
                agree = ag_runs.mean(1)
                pc = {c: st.wmean(agree, ref == c) for c in present}
                cb = (np.mean([v[0] for v in pc.values()]), np.nanmean([v[1] for v in pc.values()], 0))
                C = d["counts"][:, gi, :, pi, si].astype(np.int64)        # (n, R, 7)
                tot = 64 * R
                share = lambda k: st.wmean(C[..., k].sum(1) / tot, np.ones(n, bool))
                qd = d["quality"][:, gi, :, pi, si]                        # (n, R, 4)
                e = {"class_balanced_agreement": ci(*cb),
                     "agreement_normal_images": ci(*st.wmean(agree, y == 0)),
                     "agreement_pneumonia_images": ci(*st.wmean(agree, y == 1)),
                     "agreement_plain": ci(*st.wmean(agree, np.ones(n, bool))),
                     "auc": ci(*st.auc(P.transpose(1, 0, 2), y)),
                     "share_intact": ci(*share(0)), "share_concealed": ci(*share(1)), "share_silent": ci(*share(2)),
                     "psnr_vs_jpeg_median": ci(*st.median(psnr(qd[..., 0].mean(1)))),
                     "psnr_vs_original_median": ci(*st.median(psnr(qd[..., 1].mean(1)))),
                     "ssim_vs_jpeg": ci(*st.wmean(qd[..., 2].mean(1), np.ones(n, bool))),
                     "ssim_vs_original": ci(*st.wmean(qd[..., 3].mean(1), np.ones(n, bool))),
                     "protected_blocks_mean": float(d["protected_blocks"][pi, gi, si].mean()),
                     "qubits_used_mean": float(d["qubits_used"][pi, gi, si].mean())}
                intact_payload = tot * n - C[..., 3].sum()
                e["false_alarm_rate"] = float(C[..., 5].sum() / intact_payload) if intact_payload else None
                e["missed_damage_rate"] = float(C[..., 6].sum() / C[..., 3].sum()) if C[..., 3].sum() else None
                key = f"{pipe}/gamma={g}/{s}"
                res["results"][key] = e
                boots[key] = (cb, ag_runs)
    # paired differences used by the rules, and McNemar (secondary)
    res["differences"] = {}
    for pipe in pipes:
        for g in gammas:
            for rho in rhos:
                for rule in RULES:
                    gc = f"{pipe}/gamma={g}/gradcam/{rule}@{rho}"
                    for other in [f"variance/{rule}@{rho}", f"shuffle@{rho}", f"fixedmap/{rule}@{rho}", "none",
                                  f"random/{rule}@{rho}"]:
                        o = f"{pipe}/gamma={g}/{other}"
                        A, B = boots[gc][0], boots[o][0]
                        res["differences"][f"{gc} - {other}"] = ci(A[0] - B[0], A[1] - B[1])
                    va = boots[f"{pipe}/gamma={g}/variance/{rule}@{rho}"][1]
                    ga = boots[gc][1]
                    b_, c_ = int((ga & ~va).sum()), int((~ga & va).sum())
                    res["differences"][f"{gc} mcnemar variance"] = {
                        "gradcam_only_agrees": b_, "variance_only_agrees": c_, "pairs": int(ga.size),
                        "p_exact": float(binomtest(min(b_, c_), b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0}
    # rule comparison for every source (descriptive, D23): gain minus weight, paired
    for pipe in pipes:
        for g in gammas:
            for rho in rhos:
                for src in SOURCES:
                    A_, B_ = boots[f"{pipe}/gamma={g}/{src}/gain@{rho}"][0], boots[f"{pipe}/gamma={g}/{src}/weight@{rho}"][0]
                    res["differences"][f"{pipe}/gamma={g}/{src}/gain@{rho} - {src}/weight@{rho}"] = ci(A_[0] - B_[0], A_[1] - B_[1])
    # decision rules a, b, c (main pipeline)
    res["rules"] = {}
    for rule in RULES:
        pts = []
        for g in gammas:
            for rho in rhos:
                gc = res["results"][f"main/gamma={g}/gradcam/{rule}@{rho}"]["class_balanced_agreement"]
                no = res["results"][f"main/gamma={g}/none"]["class_balanced_agreement"]
                a_ok = gc["ci95_low"] > no["ci95_high"] and gc["ci95_low"] > floor_cb
                pts.append({"gamma": g, "rho": rho, "a": bool(a_ok), "gap": gc["value"] - no["value"],
                            "gradcam": gc, "none": no})
        A = [p for p in pts if p["a"]]
        pool = A if A else pts
        star = sorted(pool, key=lambda p: (-p["gap"], p["rho"], p["gamma"]))[0]

        def bc(p):
            k = f"main/gamma={p['gamma']}/gradcam/{rule}@{p['rho']}"
            dv = res["differences"][f"{k} - variance/{rule}@{p['rho']}"]
            ds = res["differences"][f"{k} - shuffle@{p['rho']}"]
            df = res["differences"][f"{k} - fixedmap/{rule}@{p['rho']}"]
            return {"diff_variance": dv, "diff_shuffle": ds, "diff_fixedmap": df,
                    "b": bool(dv["ci95_low"] > 0 and ds["ci95_low"] > 0), "c": bool(df["ci95_low"] > 0)}
        res["rules"][rule] = {"a_pass": bool(A), "points_passing_a": [(p["gamma"], p["rho"]) for p in A],
                              "primary_point": {"gamma": star["gamma"], "rho": star["rho"], "gradcam": star["gradcam"],
                                                "none": star["none"], "floor": floor_cb},
                              "at_primary": bc(star), "applicable": bool(A),
                              "b_at_all_points_in_A": [bool(bc(p)["b"]) for p in A],
                              "c_at_all_points_in_A": [bool(bc(p)["c"]) for p in A]}
    return res


SHOW = ["none", "shuffle", "gradcam/gain", "variance/gain", "fixedmap/gain", "random/gain",
        "gradcam/weight", "variance/weight", "fixedmap/weight", "random/weight", "full"]


def sname(s, rho):
    return s if s in ("none", "full") else f"{s}@{rho}"


def tables(res, pipe):
    L = [f"# Phase 4 pilot, {pipe} pipeline — {LABEL}\n",
         "Generated by `python scripts/phase4_summary.py`. Values: estimate [95% bootstrap CI over the 50 images]. "
         "Class-balanced agreement uses the reference label (evaluator on the error-free JPEG-75 image); the normal and "
         "pneumonia columns use the ground truth. Block shares over all blocks and runs: intact / concealed / silently "
         "wrong. None and full do not depend on rho (full = every block protected, rho = 1).\n"]
    for rho in res["rhos"]:
        L += [f"## rho = {rho}\n",
              "| gamma | Scheme | Class-balanced agreement | Normal images | Pneumonia images | AUC | Intact | Concealed | Silent | Protected blocks |"
              + (" False alarm | Missed damage |" if pipe == "checksum" else ""),
              "|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if pipe == "checksum" else "")]
        for g in res["gammas"]:
            for s in SHOW:
                e = res["results"][f"{pipe}/gamma={g}/{sname(s, rho)}"]
                L.append(f"| {g:g} | {s} | {f3(e['class_balanced_agreement'])} | {f3(e['agreement_normal_images'])} | "
                         f"{f3(e['agreement_pneumonia_images'])} | {e['auc']['value']:.3f} | {e['share_intact']['value']:.3f} | "
                         f"{e['share_concealed']['value']:.3f} | {e['share_silent']['value']:.3f} | {e['protected_blocks_mean']:.1f} |"
                         + (f" {fr(e['false_alarm_rate'])} | {fr(e['missed_damage_rate'])} |" if pipe == "checksum" else ""))
        L.append("")
    return L


def quality(res):
    L = [f"# Phase 4 pilot: image quality — {LABEL}\n",
         "Generated by `python scripts/phase4_summary.py`. PSNR: median over images of the per-image PSNR (MSE averaged "
         "over runs). SSIM: mean over images of the per-image mean over runs. Against the clean JPEG-75 decode and against "
         "the original image.\n"]
    for pipe in res["pipes"]:
        for rho in res["rhos"]:
            L += [f"## {pipe} pipeline, rho = {rho}\n",
                  "| gamma | Scheme | PSNR vs JPEG (dB) | PSNR vs original (dB) | SSIM vs JPEG | SSIM vs original |", "|---|---|---|---|---|---|"]
            for g in res["gammas"]:
                for s in SHOW:
                    e = res["results"][f"{pipe}/gamma={g}/{sname(s, rho)}"]
                    pv = lambda k: "inf" if np.isinf(e[k]["value"]) else f"{e[k]['value']:.1f}"
                    L.append(f"| {g:g} | {s} | {pv('psnr_vs_jpeg_median')} | {pv('psnr_vs_original_median')} | "
                             f"{e['ssim_vs_jpeg']['value']:.3f} | {e['ssim_vs_original']['value']:.3f} |")
            L.append("")
    return L


def figures(res):
    G = res["gammas"]
    col = {"none": "#888888", "full": "#000000", "shuffle": "#bbbbbb", "gradcam/gain": "#2a6fdb",
           "variance/gain": "#d9822b", "fixedmap/gain": "#3aa655", "gradcam/weight": "#2a6fdb",
           "variance/weight": "#d9822b", "fixedmap/weight": "#3aa655"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for k, rho in enumerate(res["rhos"]):
        for s in ["none", "shuffle", "variance/gain", "fixedmap/gain", "gradcam/gain", "variance/weight",
                  "gradcam/weight", "full"]:
            E = [res["results"][f"main/gamma={g}/{sname(s, rho)}"]["class_balanced_agreement"] for g in G]
            v = np.array([e["value"] for e in E]); lo = np.array([e["ci95_low"] for e in E]); hi = np.array([e["ci95_high"] for e in E])
            ls = "--" if s.endswith("/weight") else "-"
            ax[k].plot(G, v, ls, marker="o", ms=3, color=col[s], label=s, lw=1.6 if "gradcam" in s else 1.1)
            if s in ("gradcam/gain", "variance/gain", "none"):
                ax[k].fill_between(G, lo, hi, color=col[s], alpha=0.12)
        ax[k].axhline(res["flat_floor"]["class_balanced"], color="#c0392b", lw=1, ls=":", label="flat-image floor")
        ax[k].set_xscale("log"); ax[k].set_xticks(G); ax[k].set_xticklabels([f"{g:g}" for g in G], fontsize=7)
        ax[k].set_title(f"rho = {rho} (main pipeline)", fontsize=10); ax[k].set_xlabel("gamma"); ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("Class-balanced diagnosis agreement")
    ax[1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Pilot, 50 validation images, 20 runs: shaded = 95% CI (Grad-CAM gain, variance gain, none); dashed = weight rule", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "phase4_agreement.png", dpi=140)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    rho = res["rhos"][0]
    for k, (cls, key) in enumerate([("normal images", "agreement_normal_images"), ("pneumonia images", "agreement_pneumonia_images")]):
        for s in ["none", "shuffle", "variance/gain", "fixedmap/gain", "gradcam/gain", "full"]:
            v = [res["results"][f"main/gamma={g}/{sname(s, rho)}"][key]["value"] for g in G]
            ax[k].plot(G, v, marker="o", ms=3, color=col[s], label=s)
        ax[k].set_xscale("log"); ax[k].set_xticks(G); ax[k].set_xticklabels([f"{g:g}" for g in G], fontsize=7)
        ax[k].set_title(f"{cls}, rho = {rho}", fontsize=10); ax[k].set_xlabel("gamma"); ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("Agreement with the clean-image label"); ax[1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "phase4_per_class.png", dpi=140)

    g = 0.08 if 0.08 in G else G[-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for k, pipe in enumerate(res["pipes"]):
        names = ["none", "shuffle", "variance/gain", "fixedmap/gain", "gradcam/gain", "full"]
        E = [res["results"][f"{pipe}/gamma={g}/{sname(s, rho)}"] for s in names]
        bottom = np.zeros(len(names))
        for part, c in [("share_intact", "#3aa655"), ("share_concealed", "#f1c40f"), ("share_silent", "#c0392b")]:
            v = np.array([e[part]["value"] for e in E])
            ax[k].bar(names, v, bottom=bottom, color=c, label=part.replace("share_", ""))
            bottom += v
        ax[k].set_title(f"{pipe} pipeline, gamma = {g}, rho = {rho}", fontsize=10)
        ax[k].tick_params(axis="x", labelsize=7, rotation=25)
    ax[0].set_ylabel("Share of blocks"); ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "phase4_block_fate.png", dpi=140)


def report(res):
    fl = res["flat_floor"]
    L = [f"# Phase 4 pilot report — {LABEL}\n",
         f"Generated by `python scripts/phase4_summary.py`. {res['n_images']} validation images "
         f"({res['ground_truth_counts']}); reference labels {res['reference_counts']} "
         f"({res['reference_differs_from_ground_truth']} differ from the ground truth). gamma = "
         f"{', '.join(f'{g:g}' for g in res['gammas'])}; rho = {res['rhos']}; {res['runs']} runs. Flat-image floor: "
         f"class-balanced {fl['class_balanced']:.2f}, AUC 0.50 (flat images are called "
         f"{sorted(set(fl['predicted']))}).\n", "## Decision rules (fixed before running; main pipeline)\n",
         "| Rule | a. works at all | Primary point | Grad-CAM vs none (class-balanced) | b. vs variance | b. vs shuffle | b | c. vs fixed map | c |",
         "|---|---|---|---|---|---|---|---|---|"]
    for rule, r in res["rules"].items():
        p, at = r["primary_point"], r["at_primary"]
        mark = (lambda x: "PASS" if x else "FAIL") if r["applicable"] else (lambda x: "n/a")
        L.append(f"| {rule} | {'PASS' if r['a_pass'] else 'FAIL'} ({len(r['points_passing_a'])} of 16 points) | "
                 f"gamma {p['gamma']:g}, rho {p['rho']} | {f3(p['gradcam'])} vs {f3(p['none'])} | {fd(at['diff_variance'])} | "
                 f"{fd(at['diff_shuffle'])} | {mark(at['b'])} | {fd(at['diff_fixedmap'])} | {mark(at['c'])} |")
    for rule, r in res["rules"].items():
        if r["applicable"]:
            L.append(f"\n- {rule} rule: b holds at {sum(r['b_at_all_points_in_A'])} and c at {sum(r['c_at_all_points_in_A'])} "
                     f"of the {len(r['points_passing_a'])} points that pass a.")
    L += ["\n## Gain rule minus weight rule, same source (main pipeline, class-balanced agreement, paired 95% CI)\n",
          "| rho | gamma | " + " | ".join(SOURCES) + " |", "|---|---|" + "---|" * len(SOURCES)]
    for rho in res["rhos"]:
        for g in [g for g in res["gammas"] if g in (0.04, 0.08, 0.12)]:
            L.append(f"| {rho} | {g:g} | " + " | ".join(
                fd(res["differences"][f"main/gamma={g}/{s}/gain@{rho} - {s}/weight@{rho}"]) for s in SOURCES) + " |")
    L += ["\n## Headline (main pipeline): class-balanced agreement; normal / pneumonia images\n"]
    for rho in res["rhos"]:
        Gs = [g for g in res["gammas"] if g in (0.01, 0.04, 0.08, 0.12)]
        L += [f"**rho = {rho}**\n", "| Scheme | " + " | ".join(f"gamma {g:g}" for g in Gs) + " |", "|---|" + "---|" * len(Gs)]
        for s in SHOW:
            cells = []
            for g in Gs:
                e = res["results"][f"main/gamma={g}/{sname(s, rho)}"]
                cells.append(f"{e['class_balanced_agreement']['value']:.2f} ({e['agreement_normal_images']['value']:.2f} / "
                             f"{e['agreement_pneumonia_images']['value']:.2f})")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Checksum variant vs main (rho = 0.25, gain rule): class-balanced agreement; silent / concealed share; false alarm, missed damage\n",
          "| gamma | Scheme | Main | Checksum |", "|---|---|---|---|"]
    rho = res["rhos"][0]
    for g in [g for g in res["gammas"] if g in (0.01, 0.04, 0.08, 0.12)]:
        for s in ["none", "gradcam/gain", "variance/gain"]:
            m = res["results"][f"main/gamma={g}/{sname(s, rho)}"]; c = res["results"][f"checksum/gamma={g}/{sname(s, rho)}"]
            L.append(f"| {g:g} | {s} | {m['class_balanced_agreement']['value']:.3f}; silent {m['share_silent']['value']:.2f}, "
                     f"concealed {m['share_concealed']['value']:.2f} | {c['class_balanced_agreement']['value']:.3f}; silent "
                     f"{c['share_silent']['value']:.3f}, concealed {c['share_concealed']['value']:.2f}; false alarm "
                     f"{fr(c['false_alarm_rate'])}, missed {fr(c['missed_damage_rate'])} |")
    L += ["\nFigures: `figures/phase4_agreement.png`, `figures/phase4_per_class.png`, `figures/phase4_block_fate.png`. "
          "Full tables: `tables_main.md`, `tables_checksum.md`, `quality.md` in this folder."]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(OUTPUTS / "phase4" / f"pilot_sim{'_smoke' if a.smoke else ''}.npz")
    res = analyse(d)
    sfx = "_smoke" if a.smoke else ""
    save_json(res, OUT / f"summary{sfx}.json")
    (OUT / f"tables_main{sfx}.md").write_text("\n".join(tables(res, "main")) + "\n")
    (OUT / f"tables_checksum{sfx}.md").write_text("\n".join(tables(res, "checksum")) + "\n")
    (OUT / f"quality{sfx}.md").write_text("\n".join(quality(res)) + "\n")
    (OUT / f"pilot_report{sfx}.md").write_text("\n".join(report(res)) + "\n")
    if not a.smoke:
        figures(res)
    print("\n".join(report(res)))


if __name__ == "__main__":
    main()
