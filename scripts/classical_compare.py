"""Quantum [[144,12,12]] code vs classical codes at equal qubit cost, X-basis readout (4 Dec 2026).
Rules: IMPLEMENTATION_LOG.md, "Work package: quantum code vs classical codes at equal qubit cost", fixed before running.

Every scheme sees the same binary symmetric channel BSC(p_u), one use per qubit (exact for X readout with noiseless
syndromes, Aer check 3). Part 1 (code level):
  (a) repetition n = 3, 5, 12, majority vote (n = 12: 6-6 tie broken by a fair coin), exact;
  (b) extended Golay [24,12,8] with every bit repeated 6 times = [144,12,48], exact ML decoding over all 4,096
      codewords; union bound (upper bound) at every gamma, Monte Carlo next to it;
  (c) the quantum code's P_L from the existing pools (read only).

Usage: python scripts/classical_compare.py --part 1 [--shots 1000000]
Writes results/classical_compare/part1.{md,json}.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmit import qldpc as q  # noqa: E402

GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
STRESS_P = [0.10, 0.15, 0.20]
REPS = [3, 5, 12]
SEED = 4201
GOLAY_GEN_POLY = [1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]       # 1 + x^2 + x^4 + x^5 + x^6 + x^10 + x^11 (low -> high)
INNER_REP = 6


# ---------------------------------------------------------------- repetition


def rep_fail(n: int, p: float) -> float:
    """Exact majority-vote failure of one bit sent n times over BSC(p); even n: tie broken by a fair coin."""
    f = sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
    if n % 2 == 0:
        f += 0.5 * comb(n, n // 2) * p ** (n // 2) * (1 - p) ** (n // 2)
    return f


def pep(d: int, p: float) -> float:
    """Pairwise error probability between two words at Hamming distance d (ties count 1/2)."""
    return rep_fail(d, p)


# ---------------------------------------------------------------- Golay


def golay24():
    """Extended Golay [24,12,8]: cyclic [23,12,7] code from GOLAY_GEN_POLY plus an overall parity bit.
    Returns (systematic generator G (12 x 24), info positions, all 4096 codewords)."""
    g = np.array(GOLAY_GEN_POLY, np.uint8)
    G = np.zeros((12, 23), np.uint8)
    for i in range(12):
        G[i, i:i + 12] = g
    G = np.hstack([G, G.sum(1, keepdims=True) % 2]).astype(np.uint8)
    R, piv = q.gf2_rref(G)
    assert len(piv) == 12
    C = (np.array(list(itertools.product((0, 1), repeat=12)), np.int64) @ R.astype(np.int64)) % 2
    return R.astype(np.uint8), list(piv), C.astype(np.uint8)


def weight_enumerator(C):
    w = C.sum(1)
    return {int(k): int(v) for k, v in zip(*np.unique(w, return_counts=True))}


def golay_union_bound(A: dict, p: float) -> float:
    return float(sum(a * pep(INNER_REP * w, p) for w, a in A.items() if w > 0))


def golay_mc(C, piv, p, shots, rng, batch=50_000):
    """Monte Carlo of exact ML decoding. By linearity and channel symmetry the all-zero codeword is sent.
    K[i] = flips among the 6 copies of Golay bit i; distance gain of codeword c over 0: D(c) = sum_{i in c} (6 - 2 K_i).
    Group failure: 1 if min_{c != 0} D < 0; if min = 0 with t - 1 nonzero ties, 1 - 1/t (random tie-break).
    Per-bit: one random choice among the tied best codewords, its info bits read at the systematic positions."""
    Cf = C.astype(np.float32)
    nz = C.any(1)
    fail_exp = 0.0; info_flips = 0; n = 0
    for s in range(0, shots, batch):
        b = min(batch, shots - s)
        K = rng.binomial(INNER_REP, p, (b, 24)).astype(np.float32)
        D = (INNER_REP - 2 * K) @ Cf.T                          # (b, 4096); D[:, 0] = 0 for the zero codeword
        mn = D.min(1)
        best = D == mn[:, None]
        t = best.sum(1)
        fail_exp += float(np.where(mn < 0, 1.0, np.where(mn == 0, 1 - 1 / t, 0.0)).sum())
        # random choice among the best (for per-bit counts)
        r = rng.random(best.shape) * best
        pick = r.argmax(1)
        info_flips += int(C[pick][:, piv].sum())
        n += b
    return fail_exp, info_flips, n


# ---------------------------------------------------------------- quantum pools


def pool_table():
    out = {}
    for f in ("pl_curve_low_gamma.json", "pl_curve.json"):
        for e in json.load(open(ROOT / "results" / "qldpc" / f))["results"].values():
            if e["lambda"] == 0:
                out[round(e["gamma"], 6)] = {"P_L": e["P_L_z"], "per_bit": e["per_bit_flip_rate_z"]}
    return out


def cp(k, n):
    if k == 0:
        return 0.0, 1 - 0.05 ** (1 / n)
    ci = binomtest(int(k), int(n)).proportion_ci(0.95, method="exact")
    return float(ci.low), float(ci.high)


def sci(x):
    return "0" if x == 0 else f"{x:.2e}"


def part1(shots):
    G, piv, C = golay24()
    A1 = weight_enumerator(C)
    assert A1 == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, A1
    rng_root = np.random.SeedSequence(SEED)
    pools = pool_table()
    rows, stress = [], []
    points = [(g, float(q.p_unprotected(g))) for g in GAMMAS] + [(None, p) for p in STRESS_P]
    child = rng_root.spawn(len(points))
    for (g, p), ss in zip(points, child):
        rng = np.random.default_rng(ss)
        ub = golay_union_bound(A1, p)
        fexp, infl, n = golay_mc(C, piv, p, shots, rng)
        k_round = int(round(fexp))
        lo, hi = cp(k_round, n)
        golay = {"union_bound": ub, "mc_group_failure": fexp / n, "mc_failures_expected": fexp, "mc_shots": n,
                 "mc_ci95": [lo, hi], "mc_per_bit": infl / (12 * n),
                 "bound_vs_mc_ok": None if fexp < 10 else bool(lo <= ub)}
        if g is None:
            stress.append({"p": p, "golay": golay})
            continue
        reps = {}
        for nrep in REPS:
            f = rep_fail(nrep, p)
            reps[nrep] = {"bit": f, "group12": 1 - (1 - f) ** 12, "extra_per_bit": nrep - 1}
        pl = pools[round(g, 6)]
        rows.append({"gamma": g, "p_u": p, "unprotected": {"bit": p, "group12": 1 - (1 - p) ** 12},
                     "rep": reps, "golay": golay, "quantum": pl})
        print(f"gamma={g}: p_u {p:.5f}; rep3 {reps[3]['group12']:.2e} rep5 {reps[5]['group12']:.2e} "
              f"rep12 {reps[12]['group12']:.2e}; Golay UB {ub:.2e} MC {fexp/n:.2e}; quantum {pl['P_L']['value']:.2e}",
              flush=True)
    for s in stress:
        gm = s["golay"]
        print(f"stress p={s['p']}: Golay UB {gm['union_bound']:.3e}, MC {gm['mc_group_failure']:.3e} "
              f"[{gm['mc_ci95'][0]:.3e}, {gm['mc_ci95'][1]:.3e}]", flush=True)
    return {"golay": {"construction": "extended Golay [24,12,8] (cyclic [23,12,7], generator 1+x^2+x^4+x^5+x^6+x^10+x^11, "
                                      "plus overall parity) with each bit repeated 6 times = [144,12,48]",
                      "weight_enumerator_24": A1, "info_positions": piv, "decoder": "exact ML (min Hamming distance "
                      "over 4096 codewords), random tie-break"},
            "seed": SEED, "shots": shots, "rows": rows, "stress": stress}


def write_md(res, path):
    L = ["# Quantum [[144,12,12]] code vs classical codes at equal qubit cost (code level, lambda = 0)\n",
         "Generated by `python scripts/classical_compare.py --part 1`. Rules fixed before running "
         "(IMPLEMENTATION_LOG.md, 4 Dec 2026). Every scheme sees the same binary symmetric channel with flip rate "
         "p_u per qubit, which is exact for X-basis readout with noiseless syndromes (Aer check 3). "
         "Failure of a 12-bit group = any of the 12 payload bits wrong.\n",
         "Schemes and extra qubits per payload bit:\n",
         "- Repetition n = 3 / 5 / 12, majority vote (n = 12: 6–6 tie broken by a fair coin), exact: 2 / 4 / 11.",
         f"- Classical [144, 12, 48]: {res['golay']['construction']}; {res['golay']['decoder']}. Exact failure "
         "is not available in closed form; the union bound (an upper bound, tight when small) is given at every gamma, "
         f"with Monte Carlo ({res['shots']:,} codewords per point, seed {res['seed']}) next to it: 11.",
         "- Quantum [[144,12,12]], BP+OSD, P_L from the existing 1,000,000-codeword pools (read only): 11.\n",
         "## 12-bit group failure probability\n",
         "| gamma | p_u | unprotected (0 extra) | rep-3 (2) | rep-5 (4) | rep-12 (11) | Golay×6 [144,12,48] (11): "
         "union bound | Golay×6: Monte Carlo | quantum [[144,12,12]] (11): P_L [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        gm = r["golay"]; ql = r["quantum"]["P_L"]
        qtxt = (f"0 (< {ql['ci95_high']:.1e})" if ql["zero_failures_one_sided_upper_bound"] else
                f"{ql['value']:.2e} [{ql['ci95_low']:.2e}, {ql['ci95_high']:.2e}]")
        mc = (f"0 (< {gm['mc_ci95'][1]:.1e})" if gm["mc_failures_expected"] == 0 else f"{gm['mc_group_failure']:.2e}")
        L.append(f"| {r['gamma']:g} | {r['p_u']:.5f} | {r['unprotected']['group12']:.4f} | "
                 f"{r['rep'][3]['group12']:.2e} | {r['rep'][5]['group12']:.2e} | {r['rep'][12]['group12']:.2e} | "
                 f"{gm['union_bound']:.1e} | {mc} | {qtxt} |")
    L += ["", "## Per-bit failure probability\n",
          "| gamma | p_u (unprotected) | rep-3 | rep-5 | rep-12 | Golay×6 (Monte Carlo) | quantum (pools) |",
          "|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        gm = r["golay"]
        L.append(f"| {r['gamma']:g} | {r['p_u']:.5f} | {r['rep'][3]['bit']:.2e} | {r['rep'][5]['bit']:.2e} | "
                 f"{r['rep'][12]['bit']:.2e} | {sci(gm['mc_per_bit'])} | {sci(r['quantum']['per_bit'])} |")
    L += ["", "## Check of the Golay decoder and bound at higher flip rates (not part of the gamma grid)\n",
          "| p | union bound | Monte Carlo [95% CI] (expected failures) |", "|---|---|---|"]
    for s in res["stress"]:
        gm = s["golay"]
        L.append(f"| {s['p']:g} | {gm['union_bound']:.3e} | {gm['mc_group_failure']:.3e} "
                 f"[{gm['mc_ci95'][0]:.3e}, {gm['mc_ci95'][1]:.3e}] ({gm['mc_failures_expected']:.0f}) |")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--shots", type=int, default=1_000_000)
    a = ap.parse_args()
    if a.part != 1:
        raise SystemExit("Part 2 is not implemented yet (waits for Firdous after Part 1).")
    res = part1(a.shots)
    out = ROOT / "results" / "classical_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "part1.json").write_text(json.dumps(res, indent=1, default=str))
    write_md(res, out / "part1.md")


if __name__ == "__main__":
    main()
