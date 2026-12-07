"""Rate-1/3 polar code vs three-fold repetition at codeword level (POLAR_PLAN.md, DECISIONS.md D90).

No images, no test set. Writes results/classical_compare/polar.md, polar.json and
figures/polar_group_failure_vs_gamma.{png,pdf}.

Usage: python scripts/polar_compare.py [--n 1000000] [--workers 12]
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import beta

from qmit.polar import PolarCode
from qmit.qldpc import p_unprotected
from qmit.utils import ROOT, RESULTS, run_metadata, save_json

GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
NS = [64, 256, 1024]
G_DESIGN, G_PRIMARY = 0.12, 0.12
L = 8
CHUNK, SUB = 10_000, 1_000
SEED, BOOT_SEED, BOOT = 4401, 12345, 2000
DECODERS = ["SC", "SCL-8"]
GROUP = 12


def rep3(p):
    q = 3 * p * p - 2 * p ** 3
    return q, 1 - (1 - q) ** GROUP


def run_chunk(args):
    N, g, c, n = args
    K = N // 3
    p = p_unprotected(g)
    code = PolarCode(N, K, p_unprotected(G_DESIGN))
    ng = K // GROUP
    rng = np.random.default_rng([SEED, N, round(10000 * g), c])
    msg = rng.integers(0, 2, (n, K)).astype(np.uint8)
    flips = (rng.random((n, N)) < p).astype(np.uint8)
    gidx = rng.integers(0, ng, n)
    y = code.encode(msg) ^ flips
    llr = (1 - 2 * y.astype(np.float64)) * np.log((1 - p) / p)
    out, wrong = {}, {}
    for dec in DECODERS:
        est = np.concatenate([code.decode_sc(llr[s:s + SUB]) if dec == "SC" else code.decode_scl(llr[s:s + SUB], L)
                              for s in range(0, n, SUB)])
        err = est != msg
        per_cw = err.sum(1)
        gfail = err[:, :ng * GROUP].reshape(n, ng, GROUP).any(2)
        wrong[dec] = per_cw > 0
        out[dec] = {"bit_err_hist": np.bincount(per_cw, minlength=K + 1),
                    "codeword_errors": int(wrong[dec].sum()),
                    "group_random_fail": int(gfail[np.arange(n), gidx].sum()),
                    "groups_all_fail": int(gfail.sum()), "groups_all": n * ng}
    disagree = {"only_SC_wrong": int((wrong["SC"] & ~wrong["SCL-8"]).sum()),
                "only_SCL_wrong": int((wrong["SCL-8"] & ~wrong["SC"]).sum())}
    return N, g, n, out, disagree


def cp(k, n):
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def upper0(n):
    return 1 - 0.05 ** (1 / n)


def verdict(est, ref):
    hi = est["upper_bound_one_sided"] if est["count"] == 0 else est["ci95_high"]
    lo = 0.0 if est["count"] == 0 else est["ci95_low"]
    if hi < ref:
        return "polar better"
    if lo > ref:
        return "repetition better"
    return "no clear difference"


def summarise(acc, n_total):
    brng = np.random.default_rng(BOOT_SEED)
    res = {"meta": run_metadata(), "plan": "results/classical_compare/POLAR_PLAN.md", "seed": SEED, "n_codewords": n_total,
           "design_gamma": G_DESIGN, "design_p": p_unprotected(G_DESIGN), "list_size": L, "codes": {}, "rep3": {}}
    for g in GAMMAS:
        q, R = rep3(p_unprotected(g))
        res["rep3"][str(g)] = {"p_u": p_unprotected(g), "ber": q, "group_failure": R}
    for N in NS:
        K = N // 3
        code = PolarCode(N, K, p_unprotected(G_DESIGN))
        cres = {"N": N, "K": K, "extra_per_payload_bit": (N - K) / K, "groups_per_codeword": K // GROUP,
                "leftover_bits": K % GROUP, "info_set": code.info.tolist(), "gammas": {}}
        for g in GAMMAS:
            a = acc[(N, g)]
            n = a["n"]
            q, R = rep3(p_unprotected(g))
            gr = {"p_u": p_unprotected(g), "disagreement": a["disagree"], "decoders": {}}
            for dec in DECODERS:
                d = a[dec]
                hist = d["bit_err_hist"]
                bits = int((np.arange(len(hist)) * hist).sum())
                ber = bits / (n * K)
                if bits:
                    draws = brng.multinomial(n, hist / n, size=BOOT)
                    bb = (draws * np.arange(len(hist))).sum(1) / (n * K)
                    ber_ci = [float(np.percentile(bb, 2.5, method="nearest")), float(np.percentile(bb, 97.5, method="nearest"))]
                else:
                    ber_ci = [0.0, upper0(n)]
                k = d["group_random_fail"]
                glo, ghi = cp(k, n)
                grp = {"count": k, "n": n, "value": k / n, "ci95_low": glo, "ci95_high": ghi,
                       "upper_bound_one_sided": upper0(n) if k == 0 else None}
                cw = d["codeword_errors"]
                clo, chi = cp(cw, n)
                berd = {"count": bits, "value": ber, "ci95_low": ber_ci[0], "ci95_high": ber_ci[1],
                        "upper_bound_one_sided": upper0(n) if bits == 0 else None}
                gr["decoders"][dec] = {
                    "ber": berd,
                    "group_failure": grp,
                    "group_failure_all_groups": {"fail": d["groups_all_fail"], "groups": d["groups_all"],
                                                 "value": d["groups_all_fail"] / d["groups_all"]},
                    "codeword_error": {"count": cw, "value": cw / n, "ci95_low": clo, "ci95_high": chi,
                                       "upper_bound_one_sided": upper0(n) if cw == 0 else None},
                    "verdict_group": verdict(grp, R),
                    "verdict_ber": verdict(berd if bits else {**berd, "count": 0}, q),
                }
            cres["gammas"][str(g)] = gr
        res["codes"][str(N)] = cres
    return res


def fmt(x):
    return "0" if x == 0 else f"{x:.2e}"


def interval(e):
    if e["count"] == 0:
        return f"0 (< {fmt(e['upper_bound_one_sided'])})"
    return f"{fmt(e['value'])} [{fmt(e['ci95_low'])}, {fmt(e['ci95_high'])}]"


def write_md(res, secs):
    L_ = ["# Rate-1/3 polar code vs three-fold repetition (codeword level, λ = 0)", "",
          "Generated by `python scripts/polar_compare.py`. Plan fixed and committed before the run: "
          "`results/classical_compare/POLAR_PLAN.md`, DECISIONS.md D90. Unit tests: `tests/test_polar.py`. "
          "No images, no test set; no existing result file changed.", "",
          f"Binary symmetric channel with flip probability p_u(γ). Polar: G_N = F^⊗m (natural order), Bhattacharyya "
          f"construction at p_d = p_u({G_DESIGN}) = {res['design_p']:.6f} (one frozen set per N), exact check-node update, "
          f"SC and SCL with L = {L} (no CRC), same received words for both. {res['n_codewords']:,} codewords per (N, γ), "
          f"seed [{SEED}, N, round(10000γ), chunk]. Repetition-3: majority vote, exact. Run time {secs:.0f} s.", "",
          f"**Design flip probability:** one, not one per γ. The frozen sets were built once per N, at p_d = p_u({G_DESIGN}) = "
          f"{res['design_p']:.6f}, and the same code was used at all eight γ. At each γ the decoders use that γ's true p_u "
          "in the channel LLRs.", "",
          "**12-bit group failure** (the quantity of the paper's codeword table): probability that a group of 12 payload "
          "bits has at least one error. Polar: payload bits of a codeword in payload order are cut into consecutive groups "
          "of 12 (⌊K/12⌋ groups; leftover bits only in BER); one group per codeword is chosen at random, giving independent "
          "trials, with a Clopper–Pearson 95% interval, or the one-sided 95% upper bound when no failure is seen. "
          "Repetition-3: 1 − (1 − q)¹², q = 3p² − 2p³.", "",
          "**Rule** (fixed in the plan): polar better if the upper end is below the repetition-3 value; repetition better if "
          "the lower end is above it; otherwise no clear difference. **Primary verdict: γ = 0.12.**", "",
          "## Primary verdicts (γ = 0.12, 12-bit group failure)", "",
          f"Repetition-3: {res['rep3'][str(G_PRIMARY)]['group_failure']:.4e}.", "",
          "| N | K | extra bits per payload bit | decoder | group failure [95% CI] | verdict |", "|---|---|---|---|---|---|"]
    for N in NS:
        c = res["codes"][str(N)]
        for dec in DECODERS:
            d = c["gammas"][str(G_PRIMARY)]["decoders"][dec]
            L_.append(f"| {N} | {c['K']} | {c['extra_per_payload_bit']:.3f} | {dec} | {interval(d['group_failure'])} | "
                      f"**{d['verdict_group']}** |")
    L_ += ["", "Repetition-3 uses 2.000 extra bits per payload bit.", "",
           "## 12-bit group failure at every γ (secondary except γ = 0.12)", "",
           "| γ | p_u | rep-3 (exact) | " + " | ".join(f"N={N} {dec}" for N in NS for dec in DECODERS) + " |",
           "|---" * (3 + 2 * len(NS)) + "|"]
    for g in GAMMAS:
        r = res["rep3"][str(g)]
        cells = []
        for N in NS:
            for dec in DECODERS:
                d = res["codes"][str(N)]["gammas"][str(g)]["decoders"][dec]
                cells.append(f"{interval(d['group_failure'])} ({d['verdict_group']})")
        L_.append(f"| {g} | {r['p_u']:.5f} | {r['group_failure']:.3e} | " + " | ".join(cells) + " |")
    L_ += ["", "## Bit error rate after decoding (secondary)", "",
           "Polar BER pools all K payload bits; 95% CI by bootstrap over codewords (2000 resamples, seed 12345); when no "
           "bit is wrong, the one-sided bound on the codeword error rate (which bounds BER) is shown.", "",
           "| γ | rep-3 q (exact) | " + " | ".join(f"N={N} {dec}" for N in NS for dec in DECODERS) + " |",
           "|---" * (2 + 2 * len(NS)) + "|"]
    for g in GAMMAS:
        r = res["rep3"][str(g)]
        cells = []
        for N in NS:
            for dec in DECODERS:
                d = res["codes"][str(N)]["gammas"][str(g)]["decoders"][dec]
                cells.append(f"{interval(d['ber'])} ({d['verdict_ber']})")
        L_.append(f"| {g} | {r['ber']:.3e} | " + " | ".join(cells) + " |")
    L_ += ["", "## Codeword error rate, share of all groups failing, and SC/SCL disagreement", "",
           "| N | γ | decoder | codeword error [95% CI] | all-groups share (point) | only SC wrong / only SCL wrong |",
           "|---|---|---|---|---|---|"]
    for N in NS:
        for g in GAMMAS:
            gr = res["codes"][str(N)]["gammas"][str(g)]
            for dec in DECODERS:
                d = gr["decoders"][dec]
                ag = d["group_failure_all_groups"]
                dis = f"{gr['disagreement']['only_SC_wrong']} / {gr['disagreement']['only_SCL_wrong']}" if dec == "SC" else ""
                L_.append(f"| {N} | {g} | {dec} | {interval(d['codeword_error'])} | {fmt(ag['value'])} "
                          f"({ag['fail']:,} of {ag['groups']:,}) | {dis} |")
    L_ += ["", "## Codes", ""]
    for N in NS:
        c = res["codes"][str(N)]
        L_.append(f"- N = {N}, K = {c['K']}: {c['groups_per_codeword']} complete group(s) per codeword, "
                  f"{c['leftover_bits']} leftover bit(s). Information set (indices): {c['info_set']}")
    L_ += ["", "Figure: `figures/polar_group_failure_vs_gamma.png` (and .pdf).", ""]
    (RESULTS / "classical_compare" / "polar.md").write_text("\n".join(L_))


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {64: "#f47230", 256: "#00b894", 1024: "#257de0"}
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(GAMMAS, [res["rep3"][str(g)]["group_failure"] for g in GAMMAS], color="#222222", lw=2, marker="o", ms=5,
            label="Repetition-3, majority (exact)")
    for i, N in enumerate(NS):
        for j, dec in enumerate(DECODERS):
            xs = [g * (1 + 0.02 * (2 * i + j - 2.5)) for g in GAMMAS]       # small horizontal dodge for readability
            es = [res["codes"][str(N)]["gammas"][str(g)]["decoders"][dec]["group_failure"] for g in GAMMAS]
            ls = "--" if dec == "SC" else "-"
            mk = "s" if dec == "SC" else "D"
            vals = [e["value"] if e["count"] else np.nan for e in es]
            ax.plot(xs, vals, ls=ls, color=col[N], marker=mk, ms=4, mfc="white" if dec == "SC" else col[N],
                    label=f"Polar N = {N}, {dec}")
            for x, e in zip(xs, es):
                if e["count"]:
                    ax.plot([x, x], [max(e["ci95_low"], 1e-8), e["ci95_high"]], color=col[N], lw=1)
                else:
                    ax.plot(x, e["upper_bound_one_sided"], marker="v", ms=6, color=col[N],
                            mfc="white" if dec == "SC" else col[N], ls="")
    ax.set_yscale("log")
    ax.set_xlabel("γ (amplitude damping); BSC flip probability p_u(γ)")
    ax.set_ylabel("P(12-bit group has ≥ 1 error)")
    ax.set_title("Rate-1/3 polar vs repetition-3, λ = 0")
    ax.grid(alpha=0.25, which="both", lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_ylim(1e-8, 0.1)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.text(0.01, 0.005, "Bars: 95% Clopper–Pearson. ▼: one-sided 95% upper bound where no failure was seen "
             f"({res['n_codewords']:,} codewords per point).", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"polar_group_failure_vs_gamma.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from polar.json (no simulation)")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.figure_only:
        figure(json.loads((RESULTS / "classical_compare" / "polar.json").read_text()))
        return
    assert a.n % CHUNK == 0
    t0 = time.time()
    # largest jobs first
    jobs = [(N, g, c, CHUNK) for N in sorted(NS, reverse=True) for g in GAMMAS for c in range(a.n // CHUNK)]
    acc = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (N, g, n, out, dis) in enumerate(ex.map(run_chunk, jobs, chunksize=1)):
            s = acc.setdefault((N, g), {"n": 0, "disagree": {"only_SC_wrong": 0, "only_SCL_wrong": 0},
                                        **{d: None for d in DECODERS}})
            s["n"] += n
            for k in dis:
                s["disagree"][k] += dis[k]
            for d in DECODERS:
                if s[d] is None:
                    s[d] = out[d]
                else:
                    for k, v in out[d].items():
                        s[d][k] = s[d][k] + v
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s", flush=True)
    assert all(v["n"] == a.n for v in acc.values())
    res = summarise(acc, a.n)
    secs = time.time() - t0
    res["seconds"] = secs
    save_json(res, RESULTS / "classical_compare" / "polar.json")
    write_md(res, secs)
    figure(res)
    print(f"done in {secs:.0f} s")


if __name__ == "__main__":
    main()
