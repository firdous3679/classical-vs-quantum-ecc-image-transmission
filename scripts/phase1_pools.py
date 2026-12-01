"""Phase 1: codeword pools and the logical failure curve. Rules: IMPLEMENTATION_LOG.md, Phase 1.

For each (gamma, lambda): sample 1,000,000 codewords of 144 qubits (independent twirled Pauli errors),
decode Z-type errors with Hx (data bits) and X-type errors with Hz (for completeness), and store the
12-bit flip pattern of every codeword. The image simulation later draws whole codewords from these pools.
Decoder settings come from results/qldpc/decoder_sensitivity.json (final_settings).

Usage: python scripts/phase1_pools.py [--shots N] [--workers W] [--smoke]
       python scripts/phase1_pools.py --gammas 0.005 0.01 --tag low_gamma      # extra pools for the pilot (D30)
Writes outputs/qldpc/pool_g<gamma>_l<lambda>.npz (three decimals, git-ignored), results/qldpc/pl_curve[_<tag>].{md,json},
figures/pl_curve[_<tag>].png
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from qmit import qldpc as q
from qmit.utils import OUTPUTS, RESULTS, ROOT, git_commit, run_metadata, save_json

GAMMAS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
LAMBDAS = [0.0]
POOL_SEED, SAMPLE_CHUNK = 2026, 100_000


def rate(k, n):
    """Clopper-Pearson 95% CI; with k = 0 a one-sided 95% upper bound 1 - 0.05^(1/n)."""
    if k == 0:
        return {"value": 0.0, "failures": 0, "shots": n, "ci95_low": 0.0,
                "ci95_high": float(1 - 0.05 ** (1 / n)), "zero_failures_one_sided_upper_bound": True}
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return {"value": k / n, "failures": int(k), "shots": n, "ci95_low": float(ci.low), "ci95_high": float(ci.high),
            "zero_failures_one_sided_upper_bound": False}


def pool(Hx, Hz, Lx, Lz, g, lam, shots, settings, workers):
    rng = np.random.default_rng([POOL_SEED, round(1000 * g), round(1000 * lam)])
    fz, fx, cz = [], [], []
    for start in range(0, shots, SAMPLE_CHUNK):
        Ex, Ez = q.sample_paulis(rng, min(SAMPLE_CHUNK, shots - start), 144, g, lam)
        a, c = q.decode_flips(Hx, Lx, Ez, q.p_z_type(g, lam), settings, workers=workers)
        b, _ = q.decode_flips(Hz, Lz, Ex, q.p_x_type(g, lam), settings, workers=workers)
        fz.append(a); cz.append(c); fx.append(b)
    return np.concatenate(fz), np.concatenate(fx), np.concatenate(cz)


def fmt(e):
    if e["zero_failures_one_sided_upper_bound"]:
        return f"0 (0 failures; < {e['ci95_high']:.1e})"
    return f"{e['value']:.2e} [{e['ci95_low']:.2e}, {e['ci95_high']:.2e}] ({e['failures']:,})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gammas", type=float, nargs="+", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    gammas = a.gammas or (GAMMAS[-1:] if a.smoke else GAMMAS)
    shots = 2_000 if a.smoke else a.shots
    sfx = (f"_{a.tag}" if a.tag else "") + ("_smoke" if a.smoke else "")
    sens = json.load(open(RESULTS / "qldpc" / "decoder_sensitivity.json"))
    settings = sens["final_settings"]
    Hx, Hz = q.bb_code()
    Lx, Lz = q.logical_operators(Hx, Hz)
    (OUTPUTS / "qldpc").mkdir(parents=True, exist_ok=True)
    res = {"meta": run_metadata(), "code": "[[144,12,12]] bivariate bicycle (l=12, m=6)", "decoder": settings,
           "shots": shots, "pool_seed_rule": f"default_rng([{POOL_SEED}, round(1000*gamma), round(1000*lambda)])",
           "sample_chunk": SAMPLE_CHUNK, "results": {}}
    for lam in LAMBDAS:
        for g in gammas:
            t = time.time()
            fz, fx, cz = pool(Hx, Hz, Lx, Lz, g, lam, shots, settings, a.workers)
            np.savez_compressed(q.pool_path(g, lam, "_smoke" if a.smoke else ""), flips_z=fz, flips_x=fx,
                                bp_converged_z=cz, gamma=g, lam=lam, shots=shots, seed=[POOL_SEED, round(1000 * g),
                                round(1000 * lam)], settings=json.dumps(settings), git_commit=git_commit())
            nbits = q.popcount16(fz)
            pu = q.p_unprotected(g, lam)
            res["results"][f"gamma={g}/lambda={lam}"] = {
                "gamma": g, "lambda": lam, "p_z_type_per_qubit": q.p_z_type(g, lam),
                "p_x_type_per_qubit": q.p_x_type(g, lam), "p_u": pu,
                "P_L_z": rate(int((fz != 0).sum()), shots),
                "P_L_x": rate(int((fx != 0).sum()), shots),
                "per_bit_flip_rate_z": float(nbits.sum() / (12 * shots)),
                "mean_flipped_bits_given_failure_z": float(nbits[fz != 0].mean()) if (fz != 0).any() else None,
                "bp_converged_share_z": float(cz.mean()),
                "unprotected_12_bit_group_failure": float(1 - (1 - pu) ** 12),
                "seconds": time.time() - t}
            e = res["results"][f"gamma={g}/lambda={lam}"]
            print(f"gamma={g}: P_L(Z) {fmt(e['P_L_z'])}; P_L(X) {fmt(e['P_L_x'])}; {e['seconds']:.0f} s", flush=True)
    out = RESULTS / "qldpc"
    save_json(res, out / f"pl_curve{sfx}.json")

    L = ["# Logical failure rate of the [[144,12,12]] code (lambda = 0)\n",
         f"Generated by `python scripts/phase1_pools.py`. {shots:,} codewords per gamma. Decoder: BP+OSD "
         f"(`ldpc.BpOsdDecoder`), settings {settings}. Syndromes are noiseless (assumption). P_L = share of codewords "
         "with at least one of the 12 logical bits flipped, 95% Clopper–Pearson CI (failures); with zero failures, a "
         "one-sided 95% upper bound. Z-type = the data bits (X-basis encoding); X-type for completeness. Unprotected "
         "12-bit group = 1 − (1 − p_u)^12, from the formula.\n",
         "| gamma | p_u = Z-type prob. per qubit | P_L, Z-type (data bits) | Per-bit flip rate | Unprotected 12-bit group "
         "| X-type prob. per qubit | P_L, X-type | BP converged |", "|---|---|---|---|---|---|---|---|"]
    for e in res["results"].values():
        L.append(f"| {e['gamma']:g} | {e['p_u']:.5f} | {fmt(e['P_L_z'])} | {e['per_bit_flip_rate_z']:.2e} | "
                 f"{e['unprotected_12_bit_group_failure']:.4f} | {e['p_x_type_per_qubit']:.3f} | {fmt(e['P_L_x'])} | "
                 f"{e['bp_converged_share_z']:.4f} |")
    (out / f"pl_curve{sfx}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # figure
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    G = np.array([e["gamma"] for e in res["results"].values()])
    for key, label, col, mk in [("P_L_z", "Codeword failure, Z-type (data bits)", "#2a6fdb", "o"),
                                ("P_L_x", "Codeword failure, X-type", "#d9822b", "s")]:
        E = [e[key] for e in res["results"].values()]
        seen = np.array([not x["zero_failures_one_sided_upper_bound"] for x in E])
        v = np.array([x["value"] for x in E]); lo = np.array([x["ci95_low"] for x in E])
        hi = np.array([x["ci95_high"] for x in E])
        ax.errorbar(G[seen], v[seen], yerr=[v[seen] - lo[seen], hi[seen] - v[seen]], color=col, marker=mk, ms=5,
                    capsize=3, lw=1.5, label=label)
        if (~seen).any():
            ax.scatter(G[~seen], hi[~seen], color=col, marker="v", s=40, label=f"{label.split(',')[1].strip()}: upper bound (0 failures)")
    ax.plot(G, [e["unprotected_12_bit_group_failure"] for e in res["results"].values()], color="#777", ls="--",
            lw=1.2, label="12 unprotected bits (formula)")
    ax.set_yscale("log"); ax.set_xlabel("Amplitude damping gamma (lambda = 0)"); ax.set_ylabel("Failure probability")
    ax.set_title(f"[[144,12,12]] code, BP+OSD, {shots:,} codewords per point", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / f"pl_curve{sfx}.png", dpi=150)


if __name__ == "__main__":
    main()
