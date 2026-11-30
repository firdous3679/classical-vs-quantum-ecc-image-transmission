"""Table 7: lesion capture under the [[144,12,12]] qubit budget, BRISC and RSNA (current, replaces c_i = B_i).

Rules fixed in IMPLEMENTATION_LOG.md ("Table 7 recomputed with the new cost") before running:
- cost c_i = 144 ceil(B_i/12) - B_i; budget C(rho) = rho sum c_i; rho = 0.1, 0.2, 0.3;
- main rule "gain per qubit": rank by g_i / c_i, g_i = w_i (eps_u_i - eps_p_i), eps_u_i = 1 - (1-p_u)^B_i,
  eps_p_i = 1 - (1-P_L)^m_i, m_i = ceil(B_i/12), P_L = Phase 1 point estimate (results/qldpc/pl_curve.json);
- comparison rule "weight only": rank by w_i, same cost and budget;
- greedy: protect a block if it still fits, otherwise skip it and keep walking; ties: seed 0 per (gamma, rho,
  source, rule), shared over the images in test order; random source: seed 1;
- images, lesion blocks, weights and bootstrap exactly as the old table (scripts/final_capture.py, reused);
- two random baselines (DECISIONS.md D24): "random" = seed-1 uniform weights sent through each rule;
  "shuffle" = true random baseline, blocks protected in a uniformly random order (same seed-1 numbers), no rule,
  no gamma; it equals "random" under the weight rule by construction (asserted).
No channel and no code are simulated: the test counts which lesion blocks each rule would protect.

Usage: python scripts/final_capture_qubit.py
Writes results/final/capture_budget.{md,json} (main: gamma 0.04 and 0.12), results/final/capture_budget_all_gamma.md
(supplementary: all six gamma) and results/rsna/capture_budget_qubit_128.md (RSNA section 4b, recomputed).
"""
import importlib.util
import json

import numpy as np

from qmit import qldpc as q
from qmit.metrics import boot_mean
from qmit.selection import qubit_cost, select_budget_rows, select_qubit_budget_rows, select_shuffle_rows
from qmit.utils import RESULTS, ROOT, run_metadata, save_json

sp = importlib.util.spec_from_file_location("final_capture", ROOT / "scripts" / "final_capture.py")
fc = importlib.util.module_from_spec(sp)
sp.loader.exec_module(fc)          # reuse load(), SOURCES, RHOS, TIE_SEED of the old table

GAMMAS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
MAIN_GAMMAS = [0.04, 0.12]
RHOS, TIE_SEED = fc.RHOS, fc.TIE_SEED
SOURCES = fc.SOURCES + ["shuffle"]          # shuffle = true random baseline (D24)
OLD = RESULTS / "final" / "capture_budget_SUPERSEDED_cost_Bi.json"


def pl_table():
    d = json.load(open(RESULTS / "qldpc" / "pl_curve.json"))
    return {round(e["gamma"], 2): e["P_L_z"]["value"] for e in d["results"].values() if e["lambda"] == 0.0}


def mean_B(sel, B):
    return float((sel * B).sum() / sel.sum())


def run(ds, PL, old_json):
    B, les, W, subsets = fc.load(ds)
    rows = np.flatnonzero(subsets["all"])
    c = qubit_cost(B)
    cap = lambda sel: (sel[rows] & les[rows]).sum(1) / les[rows].sum(1)          # per image, over rows
    sub_idx = {k: m[rows] for k, m in subsets.items()}                             # masks within rows
    out = {"images": {k: int(m.sum()) for k, m in subsets.items()}, "results": {}}
    for rho in RHOS:
        for s in SOURCES:
            ws = "random" if s == "shuffle" else s       # old table had no shuffle: compare it with old "random"
            old_sel = select_budget_rows(W[ws], B, rho, rows, TIE_SEED)
            old_cap = cap(old_sel)
            assert old_cap.mean() == old_json[ds][f"rho={rho}/{ws}"]["capture_all"]["value"], "old table must be reproduced"
            w_sel = select_qubit_budget_rows(W[ws], B, rho, rows, TIE_SEED, rule="weight")
            if s == "shuffle":
                sh = select_shuffle_rows(W["random"], B, rho, rows)
                assert np.array_equal(sh, w_sel), "shuffle must equal random under the weight rule"
                w_sel = sh
            w_cap = cap(w_sel)
            for g in GAMMAS:
                pu, pl = q.p_unprotected(g), PL[g]
                g_sel = w_sel if s == "shuffle" else \
                    select_qubit_budget_rows(W[s], B, rho, rows, TIE_SEED, rule="gain", p_u=pu, P_L=pl)
                g_cap = cap(g_sel)
                diff = (g_sel ^ w_sel)[rows].sum(1)
                e = {"p_u": pu, "P_L": pl}
                for k, m in sub_idx.items():
                    e[f"capture_gain_{k}"] = boot_mean(g_cap[m])
                    e[f"capture_weight_{k}"] = boot_mean(w_cap[m])
                    e[f"change_vs_old_{k}"] = boot_mean(g_cap[m] - old_cap[m])
                    e[f"old_capture_{k}"] = float(old_cap[m].mean())
                e["protected_blocks_gain"] = boot_mean(g_sel[rows].sum(1))
                e["protected_blocks_weight"] = boot_mean(w_sel[rows].sum(1))
                e["mean_B_protected_gain"] = mean_B(g_sel[rows], B[rows])
                e["mean_B_protected_weight"] = mean_B(w_sel[rows], B[rows])
                e["budget_used_share_gain"] = boot_mean((g_sel * c)[rows].sum(1) / (rho * c[rows].sum(1)))
                e["blocks_differing"] = boot_mean(diff)
                e["share_images_any_difference"] = float((diff > 0).mean())
                out["results"][f"gamma={g}/rho={rho}/{s}"] = e
    return out


def f3(d, nd=3):
    return f"{d['value']:.{nd}f} [{d['ci95_low']:.{nd}f}, {d['ci95_high']:.{nd}f}]"


def fd(d):
    return f"{d['value']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]"


INTRO = ("Budget C(rho) = rho x sum c_i with c_i = 144·ceil(B_i/12) − B_i extra qubits ([[144,12,12]] code). "
         "**Gain rule** (main): blocks ranked by g_i/c_i, g_i = w_i(eps_u_i − eps_p_i). **Weight rule** (comparison): "
         "ranked by w_i. Greedy; a block that does not fit is skipped. Capture = share of an image's lesion blocks that "
         "are protected, mean over images [95% bootstrap CI]. Blocks differing = per image, blocks chosen by one rule but "
         "not the other. Change vs old = gain-rule capture minus the superseded table (c_i = B_i, weight rule), paired "
         "over images [CI]. Two random baselines: **random** = uniform random weights (seed 1) sent through each "
         "rule (under the gain rule this depends on gamma); **shuffle** = true random baseline, blocks protected in a "
         "uniformly random order with no rule and no gamma (same in both rule columns; equals random under the weight "
         "rule). Compare against shuffle. No channel is simulated.")


def table(res, ds, gammas, extra_views=False):
    L = ["| gamma | rho | Source | Capture, gain rule | Capture, weight rule | "
         + ("Capture AP, gain | Capture PA, gain | " if extra_views else "")
         + "Blocks differing (images with any) | Protected blocks, gain | Mean B_i protected, gain | Change vs old table |",
         "|---|---|---|---|---|" + ("---|---|" if extra_views else "") + "---|---|---|---|"]
    for g in gammas:
        for rho in RHOS:
            for s in SOURCES:
                e = res[ds]["results"][f"gamma={g}/rho={rho}/{s}"]
                L.append(f"| {g:.2f} | {rho} | {s} | {f3(e['capture_gain_all'])} | {f3(e['capture_weight_all'])} | "
                         + (f"{f3(e['capture_gain_AP'])} | {f3(e['capture_gain_PA'])} | " if extra_views else "")
                         + f"{e['blocks_differing']['value']:.2f} ({e['share_images_any_difference']:.2f}) | "
                           f"{f3(e['protected_blocks_gain'], 1)} | {e['mean_B_protected_gain']:.1f} | {fd(e['change_vs_old_all'])} |")
    return L


def header(ds, res):
    n = res[ds]["images"]
    return (f"BRISC 3-class, all {n['all']} test images (lesion = tumour mask)" if ds == "brisc3" else
            f"RSNA, the {n['all']} opacity test images (AP {n['AP']}, PA {n['PA']}; lesion = union of boxes)")


def main():
    PL = pl_table()
    old = json.load(open(OLD))["results"]
    res = {ds: run(ds, PL, old) for ds in ("brisc3", "rsna")}
    save_json({"meta": run_metadata(), "gammas": GAMMAS, "rhos": RHOS, "sources": SOURCES, "tie_seed": TIE_SEED,
               "P_L_used": {str(g): PL[g] for g in GAMMAS}, "results": res}, RESULTS / "final" / "capture_budget.json")
    pl_line = "P_L used (Phase 1, `results/qldpc/pl_curve.md`): " + ", ".join(
        f"gamma {g:.2f}: {PL[g]:.2e}" for g in GAMMAS) + " (0 = no failure in 1,000,000 codewords).\n"
    for fname, gammas, title in [("capture_budget.md", MAIN_GAMMAS, "Table 7: lesion capture under the qubit budget"),
                                 ("capture_budget_all_gamma.md", GAMMAS,
                                  "Table 7, supplementary: lesion capture under the qubit budget, all gamma")]:
        L = [f"# {title}\n", f"Generated by `python scripts/final_capture_qubit.py`. {INTRO}\n", pl_line]
        for ds in ("brisc3", "rsna"):
            L += [f"## {header(ds, res)}\n"] + table(res, ds, gammas, extra_views=(ds == "rsna")) + [""]
        (RESULTS / "final" / fname).write_text("\n".join(L) + "\n")
    L = ["# RSNA section 4b, recomputed: capture under the [[144,12,12]] qubit budget (128 px, opacity test images)\n",
         "Replaces section 4b of `results/rsna/context_capture_128.md` (c_i = B_i, superseded). Generated by "
         f"`python scripts/final_capture_qubit.py`. {INTRO}\n", pl_line, f"## {header('rsna', res)}\n"]
    L += table(res, "rsna", GAMMAS, extra_views=True)
    L += ["\n### Weight rule and change vs old, by view\n",
          "| gamma | rho | Source | Capture AP, weight | Capture PA, weight | Change vs old, AP | Change vs old, PA |",
          "|---|---|---|---|---|---|---|"]
    for g in GAMMAS:
        for rho in RHOS:
            for s in SOURCES:
                e = res["rsna"]["results"][f"gamma={g}/rho={rho}/{s}"]
                L.append(f"| {g:.2f} | {rho} | {s} | {f3(e['capture_weight_AP'])} | {f3(e['capture_weight_PA'])} | "
                         f"{fd(e['change_vs_old_AP'])} | {fd(e['change_vs_old_PA'])} |")
    (RESULTS / "rsna" / "capture_budget_qubit_128.md").write_text("\n".join(L) + "\n")
    print((RESULTS / "final" / "capture_budget.md").read_text())


if __name__ == "__main__":
    main()
