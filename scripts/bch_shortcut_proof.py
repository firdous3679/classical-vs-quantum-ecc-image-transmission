"""Proof of the BCH decoder shortcut (TEST_PLAN.md 1f, DECISIONS.md D84). Code level only; no images.

`bch.residual_info_flips` does not run the decoder when a codeword has at most t flips: it returns zero residual
information flips ("clean" if no flip, "corrected" otherwise). This script checks, on random codewords, that running
the full decoder (syndromes, Berlekamp-Massey, Chien search) on the received word gives exactly the same information
bits, for each of BCH(255,163), (255,131), (255,115).

Per code: N random trials (default 100,000). Trial i: k' = k for even i (full length), k' uniform in 1..k-1 for odd i
(shortened); random message of k' bits; systematic codeword; error weight w uniform in 0..t; w distinct positions
uniform among the r + k' transmitted positions; received = codeword XOR error.
Pass for a trial: (1) decoder status is 'ok' if w = 0, else 'corrected'; (2) decoded word = transmitted codeword (so
the decoded information bits equal the message, i.e. zero residual flips); (3) the decoder run on the error pattern
alone (the route the simulation takes above t) returns the same error estimate; (4) the shortcut output of
residual_info_flips is all zero with the matching outcome label.
Seeds: default_rng([4301, k, chunk]). Writes results/classical_compare/bch_shortcut_proof.json.

Usage: python scripts/bch_shortcut_proof.py [--n 100000] [--workers 12]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from qmit import bch
from qmit.utils import RESULTS, run_metadata, save_json

CHUNK = 5000


def run_chunk(args):
    k, c, start, n = args
    code = bch.get(k)
    rng = np.random.default_rng([4301, k, c])
    bad, weights = [], np.zeros(code.t + 1, np.int64)
    for i in range(start, start + n):
        kk = k if i % 2 == 0 else int(rng.integers(1, k))
        m = rng.integers(0, 2, kk).astype(np.uint8)
        cw = code.encode(m)
        w = int(rng.integers(0, code.t + 1))
        weights[w] += 1
        e = np.zeros(bch.N, np.uint8)
        e[rng.choice(code.r + kk, w, replace=False)] = 1       # positions 0..r+kk-1 = parity + transmitted info
        rx = cw ^ e
        st, est = code.decode(rx, kk)
        st2, est2 = code.decode(e, kk)
        res, out = bch.residual_info_flips(code, e[code.r:code.r + kk], e[:code.r])
        ok = (st == ("ok" if w == 0 else "corrected") and np.array_equal(rx ^ est, cw)
              and np.array_equal(est2, est) and st2 == st
              and not res.any() and out == ("clean" if w == 0 else "corrected"))
        if not ok:
            bad.append(i)
    return k, n, bad, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    jobs = [(k, c, s, min(CHUNK, a.n - s)) for k in (163, 131, 115) for c, s in enumerate(range(0, a.n, CHUNK))]
    agg = {k: {"trials": 0, "mismatches": 0, "first_mismatches": [], "weight_counts": np.zeros(bch.get(k).t + 1, np.int64)}
           for k in (163, 131, 115)}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, n, bad, wts in ex.map(run_chunk, jobs):
            agg[k]["trials"] += n
            agg[k]["mismatches"] += len(bad)
            agg[k]["first_mismatches"] = (agg[k]["first_mismatches"] + bad)[:10]
            agg[k]["weight_counts"] += wts
    out = {"meta": run_metadata(), "seconds": time.time() - t0, "codes": {}}
    for k, v in agg.items():
        code = bch.get(k)
        out["codes"][f"BCH(255,{k})"] = {"t": code.t, "trials": v["trials"], "mismatches": v["mismatches"],
                                          "first_mismatches": v["first_mismatches"],
                                          "trials_per_weight_0_to_t": v["weight_counts"].tolist(),
                                          "pass": v["mismatches"] == 0 and v["trials"] >= 100_000}
        print(f"BCH(255,{k}) t={code.t}: {v['trials']} trials, {v['mismatches']} mismatches")
    out["pass"] = all(c["pass"] for c in out["codes"].values())
    if a.n < 100_000:  # smoke run: too few trials for the check; do not overwrite the stored result (D92)
        save_json(out, RESULTS / "classical_compare" / "bch_shortcut_proof_smoke.json")
        print(f"smoke run: {a.n} trials per code is too small to be a pass/fail check (needs 100,000)"
              f" ({time.time() - t0:.0f} s)")
    else:
        save_json(out, RESULTS / "classical_compare" / "bch_shortcut_proof.json")
        print("pass:", out["pass"], f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
