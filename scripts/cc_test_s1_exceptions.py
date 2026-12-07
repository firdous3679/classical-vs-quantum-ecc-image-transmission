"""Derived listing of S1 exceptions (DECISIONS.md D89). Reads ONLY results/classical_compare/test.json.

S1 (TEST_PLAN.md 1d): uniform comparator − selective scheme, 10 differences per dataset. The statement "no selective
scheme was clearly better than uniform protection" fails for a difference whose 95% CI lies entirely below 0.
This lists, over all 8 gammas, both evaluators and every group in test.json (all images; RSNA also AP and PA):
  (A) every S1 difference with CI entirely below 0;
  (B) every S1 difference whose CI includes 0.
No new statistic is computed; values are copied from test.json. Writes results/classical_compare/test_s1_exceptions.md.

Usage: python scripts/cc_test_s1_exceptions.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "classical_compare" / "test.json"
OUT = ROOT / "results" / "classical_compare" / "test_s1_exceptions.md"
SOURCES = ("gradcam", "fixedmap", "variance", "shuffle")
SRC_NAME = {"gradcam": "Grad-CAM", "fixedmap": "fixed map", "variance": "variance", "shuffle": "shuffle"}
S1 = [("bch163/uniform", f"bch131/{s}@eq163") for s in SOURCES] + \
     [("bch131/uniform", f"rep3/{s}@1.0") for s in SOURCES] + \
     [("rep3/uniform", f"rep5/{s}@2.0") for s in ("gradcam", "fixedmap")]
UNI = {"bch163/uniform": "Uniform BCH(255,163)", "bch131/uniform": "Uniform BCH(255,131)", "rep3/uniform": "Uniform rep-3"}
SEL = {"bch131": "Selective BCH(255,131)", "rep3": "Selective rep-3", "rep5": "Selective rep-5"}
DSN = {"pneumoniamnist": "PneumoniaMNIST", "brisc3": "BRISC", "rsna": "RSNA"}
EVN = {"0": "DenseNet-121 (main)", "1": "EfficientNet-B0 (second)"}
GRP = {"all": "pooled", "AP": "AP", "PA": "PA"}


def name(a, b):
    fam, rest = b.split("/")
    return f"{UNI[a]} − {SEL[fam]}, {SRC_NAME[rest.split('@')[0]]}"


def main():
    res = json.loads(SRC.read_text())["results"]
    below, incl, n_total = [], [], 0
    for ds, r in res.items():
        for ek, ev in r["evaluators"].items():
            for grp in ("all", "AP", "PA"):
                if grp not in ev:
                    continue
                D = ev[grp]["differences"]
                for g in r["gammas"]:
                    for a, b in S1:
                        d = D[f"gamma={g}/{a} - {b}"]
                        n_total += 1
                        row = (DSN[ds], EVN[ek], GRP[grp], ev[grp]["n_images"], g, name(a, b), d)
                        if d["ci95_high"] < 0:
                            below.append(row)
                        elif d["ci95_low"] <= 0 <= d["ci95_high"]:
                            incl.append(row)

    def table(rows):
        L = ["| Dataset | Evaluator | Group (n) | γ | Difference | Value [95% CI] |", "|---|---|---|---|---|---|"]
        for ds, e, grp, n, g, nm, d in rows:
            L.append(f"| {ds} | {e} | {grp} ({n}) | {g} | {nm} | {d['value']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}] |")
        return L if rows else ["(none)"]

    groups = sum(len([g for g in ("all", "AP", "PA") if g in ev]) for r in res.values() for ev in r["evaluators"].values())
    L = ["# S1 exceptions: derived listing (addendum to test.md)", "",
         "Derived from `results/classical_compare/test.json` by `scripts/cc_test_s1_exceptions.py` (DECISIONS.md D89). "
         "No new analysis and no test image read; every value is copied from test.json. test.md and test.json are unchanged.",
         "",
         "S1 (TEST_PLAN.md 1d, secondary): uniform comparator − selective scheme. The statement \"no selective scheme was "
         "clearly better than uniform protection\" fails for a difference whose 95% CI lies entirely below 0. "
         "Class-balanced agreement; paired bootstrap, 2000 resamples, seed 12345.",
         "",
         f"Scope: 10 S1 differences × 8 gammas × {groups} dataset-evaluator-group combinations "
         "(each dataset pooled; RSNA also AP and PA; both evaluators) = "
         f"{n_total} differences.",
         "",
         f"## A. CI entirely below 0 ({len(below)} of {n_total})", ""] + table(below) + [
         "", f"## B. CI includes 0 ({len(incl)} of {n_total})", ""] + table(incl) + [
         "", f"The remaining {n_total - len(below) - len(incl)} differences have CIs entirely above 0.", "",
         "Values are rounded to 3 decimals; classification uses the unrounded values in test.json, so \"-0.000\" is a "
         "small negative number.", ""]
    OUT.write_text("\n".join(L))
    print(f"{n_total} S1 differences: {len(below)} below 0, {len(incl)} include 0 -> {OUT}")


if __name__ == "__main__":
    main()
