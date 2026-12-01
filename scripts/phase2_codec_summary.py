"""Phase 2 summary: per-block JPEG on PneumoniaMNIST (64x64, 624 test images), side channel, decoder exactness,
and what the channel does to blocks without protection and with full protection.

Seeds: corruption check default_rng(11); channel default_rng([2028, round(1000*gamma), image, run]);
figure image chosen with default_rng(0).

Usage: python scripts/phase2_codec_summary.py [--runs 5] [--workers 12]
Writes results/codec/summary.{md,json} and figures/phase2_concealment.png
"""
import argparse
import io
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from qmit import jpegblocks as jb
from qmit import qldpc as q
from qmit import transmit as tx
from qmit.data.datasets import load_split_arrays
from qmit.selection import codewords, qubit_cost
from qmit.utils import OUTPUTS, RESULTS, ROOT, run_metadata, save_json

GAMMAS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
OUT = RESULTS / "codec"


def q5(x):
    x = np.asarray(x, float)
    return {"min": float(x.min()), "p5": float(np.percentile(x, 5)), "median": float(np.median(x)),
            "mean": float(x.mean()), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def pool(g):
    return np.load(OUTPUTS / "qldpc" / f"pool_g{g:.2f}_l0.00.npz")["flips_z"]


def channel_job(args):
    i, img, runs = args
    e = jb.parse(jb.encode(img))
    out = []
    for g in GAMMAS:
        pf = pool(g)
        for run in range(runs):
            for scheme, prot in (("none", np.zeros(64, bool)), ("full", np.ones(64, bool))):
                rng = np.random.default_rng([2028, round(1000 * g), i, run, scheme == "full"])
                r = tx.transmit(e, prot, q.p_unprotected(g), pf, rng)
                out.append((g, scheme, int(r.corrupted.sum()), int((~r.decoded_ok).sum()),
                            int((r.corrupted & r.decoded_ok).sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x, y = load_split_arrays("pneumoniamnist", 64)["folds"]["test"]
    res = {"meta": run_metadata(), "dataset": "pneumoniamnist test, 64x64", "n_images": int(len(x))}

    # A. block bits, cost, side channel
    encs = [jb.parse(jb.encode(im)) for im in x]
    B = np.array([e.B for e in encs])
    sc = tx.side_channel_bits(encs[0])
    assert all(tx.side_channel_bits(e) == sc for e in encs), "same tables for every image"
    res["block_bits"] = {"B_i": q5(B), "sum_B_per_image": q5(B.sum(1)), "codewords_m_i": q5(codewords(B)),
                         "cost_c_i": q5(qubit_cost(B)), "full_protection_cost_per_image": q5(qubit_cost(B).sum(1)),
                         "c_i_over_B_i_mean": float((qubit_cost(B) / B).mean())}
    res["side_channel"] = {**sc, "max_block_bits_bound": tx.max_block_bits(encs[0]),
                           "share_of_payload_mean": float((sc["total"] / B.sum(1)).mean())}

    # B. decoder exactness against Pillow (libjpeg-turbo)
    clean_equal = sum(np.array_equal(jb.decode_image(e)[0], np.asarray(Image.open(io.BytesIO(jb.encode(im)))))
                      for e, im in zip(encs, x))
    res["exact_clean"] = {"images_equal": int(clean_equal), "images": int(len(x))}
    rng = np.random.default_rng(11)
    res["exact_corrupted"] = {}
    for p in (0.005, 0.02, 0.05):
        n = bad = bad_c = 0
        for im in x:
            d = jb.encode(im); e = jb.parse(d)
            bits = [b ^ (rng.random(len(b)) < p).astype(np.uint8) for b in e.block_bits]
            mine, ok = jb.decode_image(e, bits)
            mine_c, _ = jb.decode_image(e, bits, idct="islow_c")
            ref = np.asarray(Image.open(io.BytesIO(jb.rebuild_jpeg(d, e, bits))).convert("L"))
            for b in np.flatnonzero(ok):
                r, c = divmod(b, 8); s = (slice(r * 8, r * 8 + 8), slice(c * 8, c * 8 + 8))
                n += 1; bad += not np.array_equal(mine[s], ref[s]); bad_c += not np.array_equal(mine_c[s], ref[s])
        res["exact_corrupted"][str(p)] = {"accepted_blocks": n, "differ_islow_default": bad, "differ_islow_c": bad_c}
        print(f"exactness p={p}: {bad}/{n} differ", flush=True)

    # C. channel effect on blocks
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for out in ex.map(channel_job, [(i, im, a.runs) for i, im in enumerate(x)]) for r in out]
    rows = np.array([(g, s == "full", c, l, si) for g, s, c, l, si in rows], float)
    res["channel"] = {}
    for g in GAMMAS:
        for full in (0, 1):
            m = (rows[:, 0] == g) & (rows[:, 1] == full)
            c, l, si = rows[m, 2].sum(), rows[m, 3].sum(), rows[m, 4].sum()
            nb = m.sum() * 64
            res["channel"][f"gamma={g}/{'full' if full else 'none'}"] = {
                "blocks": int(nb), "corrupted_share": float(c / nb), "lost_share": float(l / nb),
                "silent_share": float(si / nb), "caught_share_of_corrupted": float(l / c) if c else None}
    import json
    PL = {round(e["gamma"], 2): e["P_L_z"]["value"] for e in json.load(open(RESULTS / "qldpc" / "pl_curve.json"))["results"].values()}
    for g in GAMMAS:       # expected share of protected blocks with >= 1 codeword failure (upper bound: padding flips dropped)
        res["channel"][f"gamma={g}/full"]["expected_from_P_L_at_most"] = float((1 - (1 - PL[g]) ** codewords(B)).mean())
    save_json(res, OUT / "summary.json")

    bb, f = res["block_bits"], lambda d, nd=0: f"{d['median']:.{nd}f} (mean {d['mean']:.{nd + 1}f}; {d['min']:.0f}–{d['max']:.0f})"
    L = ["# Phase 2: per-block JPEG pipeline on PneumoniaMNIST (64x64, 624 test images)\n",
         "Generated by `python scripts/phase2_codec_summary.py`. Pillow baseline JPEG, quality 75, a restart marker after "
         "every 8x8 block (64 blocks per image); own parser and Huffman decoder with libjpeg-turbo's integer IDCT.\n",
         "## Block sizes and cost\n", "| Quantity | Median (mean; min–max) |", "|---|---|",
         f"| B_i, bits per block | {f(bb['B_i'])} |", f"| Sum of B_i per image | {f(bb['sum_B_per_image'])} |",
         f"| Codewords per block m_i = ceil(B_i/12) | {f(bb['codewords_m_i'])} |",
         f"| Cost to protect c_i = 144 m_i − B_i (qubits) | {f(bb['cost_c_i'])} |",
         f"| Cost to protect the whole image, Σ c_i | {f(bb['full_protection_cost_per_image'])} |",
         f"\nMean c_i / B_i = {bb['c_i_over_B_i_mean']:.2f} (protecting a block costs about this many extra qubits per bit).",
         f"\nThe medians above are medians of separate quantities. A block of median length ({bb['B_i']['median']:.0f} bits) "
         f"needs {int(codewords(np.array([int(bb['B_i']['median'])]))[0])} codewords and costs "
         f"{int(qubit_cost(np.array([int(bb['B_i']['median'])]))[0])} qubits; the median cost over all blocks is "
         f"{bb['cost_c_i']['median']:.0f}. They differ because c_i is not monotone in B_i: inside each 12-bit step it falls "
         "by one qubit per extra bit, then jumps by 143 when one more codeword is needed.\n",
         "## Side channel (error-free, classical; overhead per image)\n",
         f"- Protection mask: {sc['mask_bits']} bits. Block lengths: {sc['length_field_bits']} bits each (enough for any "
         f"block under these tables: B_i ≤ {res['side_channel']['max_block_bits_bound']}), {sc['length_bits']} bits.",
         f"- Total {sc['total']} bits per image, on average {res['side_channel']['share_of_payload_mean']:.1%} of the "
         "image's payload bits. The JPEG header is not sent (quality, tables and size agreed in advance).\n",
         "## Decoder exactness against Pillow (libjpeg-turbo)\n",
         f"- Error-free: {res['exact_clean']['images_equal']} of {res['exact_clean']['images']} test images decode to "
         "exactly Pillow's pixels.",
         "- Corrupted (every payload bit flipped with probability p, file rebuilt and decoded by Pillow; blocks our "
         "decoder accepts compared):\n", "| p | Blocks accepted | Differ (default islow) | Differ (portable C islow) |",
         "|---|---|---|---|"]
    for p, e in res["exact_corrupted"].items():
        L.append(f"| {p} | {e['accepted_blocks']:,} | {e['differ_islow_default']} | {e['differ_islow_c']} |")
    L += [f"\n## What the channel does to blocks ({a.runs} runs per image, all 64 blocks)\n",
          "Corrupted = at least one bit flipped. Lost = fails to decode (the receiver notices and conceals it). "
          "Silent = corrupted but still decodes (the receiver cannot tell). Full protection draws codeword flip "
          "patterns from the Phase 1 pools.\n",
          "| gamma | p_u | No protection: corrupted | lost | silent | share of corrupted caught | Full protection: corrupted | expected from P_L (at most) | lost | silent |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g in GAMMAS:
        n, fu = res["channel"][f"gamma={g}/none"], res["channel"][f"gamma={g}/full"]
        L.append(f"| {g:.2f} | {q.p_unprotected(g):.4f} | {n['corrupted_share']:.4f} | {n['lost_share']:.4f} | "
                 f"{n['silent_share']:.4f} | {n['caught_share_of_corrupted']:.3f} | {fu['corrupted_share']:.2e} | "
                 f"{fu['expected_from_P_L_at_most']:.2e} | "
                 f"{fu['lost_share']:.2e} | {fu['silent_share']:.2e} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # D. figure: one normal and one pneumonia test image, no protection, two gamma, both concealment rules
    pick = np.random.default_rng(0)
    ids = [int(pick.choice(np.flatnonzero(y == c))) for c in (0, 1)]
    fig, ax = plt.subplots(2, 5, figsize=(12, 5.2))
    for r, i in enumerate(ids):
        e = jb.parse(jb.encode(x[i]))
        ax[r, 0].imshow(jb.decode_image(e)[0], cmap="gray", vmin=0, vmax=255)
        ax[r, 0].set_title(f"{['normal', 'pneumonia'][y[i]]}: clean JPEG-75", fontsize=8)
        k = 1
        for g in (0.04, 0.12):
            for fill in ("interp", "mean"):
                rr = tx.transmit(e, np.zeros(64, bool), q.p_unprotected(g), pool(g), np.random.default_rng([2028, round(1000 * g), i, 0, 0]), fill)
                ax[r, k].imshow(rr.image, cmap="gray", vmin=0, vmax=255)
                ax[r, k].set_title(f"γ={g}, no protection, {fill}\nlost {int((~rr.decoded_ok).sum())}, silent "
                                   f"{int((rr.corrupted & rr.decoded_ok).sum())} of 64", fontsize=8)
                k += 1
    for aa in ax.ravel():
        aa.axis("off")
    fig.suptitle("PneumoniaMNIST test images sent with no protection: lost blocks concealed by edge interpolation or neighbour mean", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase2_concealment.png", dpi=130)


if __name__ == "__main__":
    main()
