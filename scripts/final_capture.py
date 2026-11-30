"""SUPERSEDED (30 Nov 2026) lesion-capture test with the old cost c_i = B_i. Kept so the old table stays reproducible.
Current table: scripts/final_capture_qubit.py -> results/final/capture_budget.md.

Lesion-capture test under the qubit budget, BRISC and RSNA (was the source of the paper's capture table).

No channel and no code are involved: the test only asks which blocks a source would protect.
Rules are unchanged from Stage 5 (BRISC) and Stage 6b (RSNA); see IMPLEMENTATION_LOG.md:
- budget C(rho) = rho x sum_i B_i, cost c_i = B_i (Huffman bits of block i, per-block JPEG-75 with restart
  markers), rho = 0.1, 0.2, 0.3;
- greedy by weight; a block that does not fit is skipped and the walk goes on (qmit.selection.select_budget);
- ties broken by one generator with seed 0 per (rho, source), shared over the images in order;
  random source = uniform weights from a generator with seed 1, drawn for the whole test set;
- lesion block = any 8x8 block with at least one lesion pixel (BRISC tumour mask; RSNA union of boxes);
- sources: variance, Grad-CAM (sender only), lesion only, random. Weights are the Stage 4 / Stage 6b
  importance files (outputs/importance/brisc3_test.npz, rsna_128_test.npz);
- images: BRISC all 860 test images; RSNA the 1,024 opacity test images (also AP and PA);
- 95% percentile bootstrap CI over images, 2000 resamples, seed 12345 (qmit.metrics.boot_mean).

Usage:
  python scripts/final_capture.py            # writes results/final/capture_budget_SUPERSEDED_cost_Bi.{md,json}
  python scripts/final_capture.py --check    # also compares every value with the Stage 5 / 6b files
"""
import argparse
import json
import sys

import numpy as np

from qmit import jpegblocks as jb
from qmit.data.datasets import load_split_arrays
from qmit.metrics import boot_mean
from qmit.selection import select_budget_rows
from qmit.utils import OUTPUTS, RESULTS, run_metadata, save_json

OUT = RESULTS / "final"
RHOS = [0.1, 0.2, 0.3]
TIE_SEED, RANDOM_SEED, BLOCK = 0, 1, 8
SOURCES = ["variance", "gradcam", "lesion_only", "random"]
STEM = "capture_budget_SUPERSEDED_cost_Bi"
BANNER = "**SUPERSEDED (30 Nov 2026).** This table uses the old cost c_i = B_i (rate-1/2 ideal code) and ranks blocks by weight only. The current table uses the [[144,12,12]] cost and gain-per-qubit selection: `results/final/capture_budget.md` (`scripts/final_capture_qubit.py`). Kept for the record; do not cite."
OLD_KEY = {"brisc3": {"lesion_only": "expert_mask"}, "rsna": {"lesion_only": "expert_boxes"}}
OLD_FILES = {"brisc3": RESULTS / "stage5_pilot" / "budget_capture.json",
             "rsna": RESULTS / "rsna" / "context_capture_128.json"}


def lesion_blocks(masks):
    n, h, _ = masks.shape
    g = h // BLOCK
    return masks.reshape(n, g, BLOCK, g, BLOCK).any(axis=(2, 4)).reshape(n, -1)


def load(ds):
    """Test images, block bits, lesion blocks, weights, image subsets (rows used, in test order)."""
    data = load_split_arrays(ds, 128)
    x, y = data["folds"]["test"]
    te = (data["index"].fold == "test").to_numpy()
    masks = data["arrays"]["masks"][te].astype(bool)
    n = len(y)
    B = np.array([jb.parse(jb.encode(im, 75)).B for im in x])
    imp = np.load(OUTPUTS / "importance" / ("brisc3_test.npz" if ds == "brisc3" else "rsna_128_test.npz"))
    assert np.array_equal(imp["labels"], y), "importance weights must be in test order"
    if ds == "rsna":
        view = data["arrays"]["view"][te]
        assert np.array_equal(imp["view"], view) and np.array_equal(imp["B"], B)
        W = {"variance": imp["w_variance"], "gradcam": imp["w_gradcam"], "lesion_only": imp["w_expert_boxes"],
             "random": np.random.default_rng(RANDOM_SEED).random(imp["w_variance"].shape)}
        pos = y == 1
        subsets = {"all": pos, "AP": pos & (view == "AP"), "PA": pos & (view == "PA")}
    else:
        W = {"variance": imp["w_variance"], "gradcam": imp["w_gradcam"], "lesion_only": imp["w_expert_mask"],
             "random": np.random.default_rng(RANDOM_SEED).random((n, B.shape[1]))}
        subsets = {"all": np.ones(n, bool)}
    return B, lesion_blocks(masks), W, subsets


def capture(ds):
    B, les, W, subsets = load(ds)
    rows = np.flatnonzero(subsets["all"])
    res = {}
    for rho in RHOS:
        for s in SOURCES:
            sel = select_budget_rows(W[s], B, rho, rows, TIE_SEED)
            cap = np.full(len(B), np.nan)
            cap[rows] = (sel[rows] & les[rows]).sum(1) / les[rows].sum(1)
            e = {f"capture_{k}": boot_mean(cap[m]) for k, m in subsets.items()}
            e["protected_blocks"] = boot_mean(sel[rows].sum(1))
            e["mean_B_of_protected_block"] = float((sel[rows] * B[rows]).sum() / sel[rows].sum())
            res[f"rho={rho}/{s}"] = e
    return res, {k: int(m.sum()) for k, m in subsets.items()}


def f3(d, nd=3):
    return f"{d['value']:.{nd}f} [{d['ci95_low']:.{nd}f}, {d['ci95_high']:.{nd}f}]"


def report(res, counts):
    L = ["# Lesion capture under the qubit budget (BRISC and RSNA) — SUPERSEDED\n", BANNER + "\n",
         "Generated by `python scripts/final_capture.py`. No channel and no code: the test counts which lesion blocks "
         "each source would protect. Budget C(rho) = rho x sum B_i, cost c_i = B_i (per-block JPEG-75 bits). Greedy by "
         "weight; a block that does not fit is skipped. Ties: seed 0; random source: seed 1. Lesion block = any 8x8 "
         "block with at least one lesion pixel. Capture = share of an image's lesion blocks that are protected, mean "
         "over images [95% bootstrap CI, 2000 resamples]. Protected blocks: mean per image [CI]. Mean B_i of protected "
         "blocks: total bits of all protected blocks / number of protected blocks.\n"]
    for ds, title in [("brisc3", f"BRISC 3-class, all {counts['brisc3']['all']} test images (lesion = tumour mask; "
                                 "256 blocks per image)"),
                      ("rsna", f"RSNA, the {counts['rsna']['all']} opacity test images (AP {counts['rsna']['AP']}, "
                               f"PA {counts['rsna']['PA']}; lesion = union of expert boxes; 256 blocks per image)")]:
        extra = ds == "rsna"
        L += [f"## {title}\n",
              "| rho | Source | Capture | " + ("Capture, AP | Capture, PA | " if extra else "")
              + "Protected blocks | Mean B_i of protected blocks |",
              "|---|---|---|" + ("---|---|" if extra else "") + "---|---|"]
        for key, e in res[ds].items():
            r, s = key.split("/")
            L.append(f"| {r[4:]} | {s} | {f3(e['capture_all'])} | "
                     + (f"{f3(e['capture_AP'])} | {f3(e['capture_PA'])} | " if extra else "")
                     + f"{f3(e['protected_blocks'], 1)} | {e['mean_B_of_protected_block']:.1f} |")
        L.append("")
    return L


def check(res):
    """Compare every value with the Stage 5 (BRISC) and Stage 6b (RSNA) files. Returns (rows, n_mismatch)."""
    rows, bad = [], 0
    old = {ds: json.load(open(p)) for ds, p in OLD_FILES.items()}
    for ds in ("brisc3", "rsna"):
        for key, e in res[ds].items():
            r, s = key.split("/")
            ok_key = f"{r}/{OLD_KEY[ds].get(s, s)}"
            if ds == "brisc3":
                o = old[ds]["results"][ok_key]
                pairs = [("capture", e["capture_all"], o["capture"]),
                         ("protected_blocks", e["protected_blocks"], o["n_protected_blocks"]),
                         ("mean_B_of_protected_block", e["mean_B_of_protected_block"], o["mean_B_of_protected_block"])]
            else:
                o = old[ds]["capture_budget"][ok_key]
                pairs = [(f"capture_{k}", e[f"capture_{k}"], o[k]) for k in ("all", "AP", "PA")]
                pairs.append(("protected_blocks", e["protected_blocks"], o["n_protected_blocks"]))
            for name, new, ref in pairs:
                fields = ["value", "ci95_low", "ci95_high", "n"] if isinstance(new, dict) else [None]
                for fld in fields:
                    a = new[fld] if fld else new
                    b = ref[fld] if fld else ref
                    same = a == b
                    bad += not same
                    rows.append((ds, key, name + (f".{fld}" if fld else ""), a, b, same))
    return rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res, counts = {}, {}
    for ds in ("brisc3", "rsna"):
        res[ds], counts[ds] = capture(ds)
    save_json({"status": BANNER, "meta": run_metadata(), "rhos": RHOS, "sources": SOURCES, "tie_seed": TIE_SEED,
               "random_seed": RANDOM_SEED, "bootstrap": {"resamples": 2000, "seed": 12345},
               "images": counts, "results": res}, OUT / f"{STEM}.json")
    L = report(res, counts)
    (OUT / f"{STEM}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if a.check:
        rows, bad = check(res)
        print(f"Check against the Stage 5 / 6b files: {len(rows)} values compared, {bad} differ (exact float equality).")
        for r in rows:
            if not r[5]:
                print("DIFFERS:", r)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
