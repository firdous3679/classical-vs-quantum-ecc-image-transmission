"""Qiskit Aer cross-check of the channel and code simulation (3 Dec 2026). Rules and tolerances: IMPLEMENTATION_LOG.md,
"Qiskit Aer cross-check", fixed before running.

Runs in the separate conda env `qmit-aer` (qiskit, qiskit-aer, ldpc 2.4.1); `qmit` is not touched. Imports the code,
logical operators, channel formulas and BP+OSD from src/qmit/qldpc.py; reads the pool P_L numbers from
results/qldpc/pl_curve*.json (never the pool files). No images, no test sets.

  check 1: one unprotected qubit under the real (Kraus) amplitude + phase damping channel vs p_u
  check 2: the [[144,12,12]] code under the twirled Pauli channel, Aer stabilizer method, decoded with BP+OSD
  check 3: small codes ([[7,1,3]] Steane, [[9,1,3]] rotated surface), exact density matrix, real vs twirled channel
  check 4: imperfect X-basis readout (q), code level only

Usage (from the repository root):
  export QMIT_AER_PYTHON=/path/to/envs/qmit-aer/bin/python      # the python of the qmit-aer environment
  PYTHONPATH=src "$QMIT_AER_PYTHON" scripts/aer_check.py [--checks 1 2 3 4] [--workers 12] [--smoke]
Writes results/aer_check.json and results/aer_check.md (with --smoke: *_smoke.*).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmit import qldpc as q  # noqa: E402

try:
    import qiskit  # noqa: E402
    import qiskit_aer  # noqa: E402
except ImportError:
    raise SystemExit("qiskit / qiskit-aer are not installed in this interpreter (" + sys.executable + ").\n"
                     "Create the environment with `conda env create -f environment-aer.yml`, set QMIT_AER_PYTHON to "
                     "its python (e.g. export QMIT_AER_PYTHON=/path/to/envs/qmit-aer/bin/python), and run:\n"
                     "  PYTHONPATH=src \"$QMIT_AER_PYTHON\" scripts/aer_check.py"
                     + ("" if os.environ.get("QMIT_AER_PYTHON") else "\n(QMIT_AER_PYTHON is not set.)"))
from qiskit import QuantumCircuit  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_aer.noise import (NoiseModel, ReadoutError, amplitude_damping_error, pauli_error,  # noqa: E402
                              phase_damping_error)

GAMMAS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
LAMBDAS_1 = [0.0, 0.05]
QS = [0.001, 0.005, 0.01]
SEED1, SEED2, SEED4 = 4101, 4102, 4104


def aer_seed(*key) -> int:
    """seed_simulator for one Aer run: SeedSequence([seed, i, j, ...]).generate_state(1)[0]."""
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0])


def cp(k: int, n: int, conf: float = 0.95):
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=conf, method="exact")
    return float(ci.low), float(ci.high)


def twirl_error(g: float, lam: float = 0.0):
    p = q.pauli_probs(g, lam)
    return pauli_error([(k, p[k]) for k in ("I", "X", "Y", "Z") if p[k] > 0])


def memory_bits(result, n: int) -> np.ndarray:
    """Aer memory strings (qubit 0 rightmost) -> uint8 array (shots, n), column i = qubit i."""
    mem = result.get_memory()
    a = np.frombuffer("".join(mem).encode(), dtype=np.uint8).reshape(len(mem), n) - 48
    return a[:, ::-1].astype(np.uint8)


# ---------------------------------------------------------------- check 1


def check1_circuit(b: int, g: float, lam: float, measure: bool):
    qc = QuantumCircuit(1, 1 if measure else 0)
    if b:
        qc.x(0)
    qc.h(0)
    qc.append(amplitude_damping_error(g), [0])            # real channel, Kraus, not twirled
    if lam > 0:
        qc.append(phase_damping_error(lam), [0])
    qc.h(0)
    if measure:
        qc.measure(0, 0)
    else:
        qc.save_probabilities([0])
    return qc


def check1_point(b: int, g: float, lam: float, shots: int, seed: int):
    exact_sim = AerSimulator(method="density_matrix")
    pr = exact_sim.run(check1_circuit(b, g, lam, False)).result().data(0)["probabilities"]
    p_exact = float(pr[1 - b])
    traj_sim = AerSimulator(method="statevector")       # Kraus operators sampled per shot (trajectories)
    res = traj_sim.run(check1_circuit(b, g, lam, True), shots=shots, seed_simulator=seed).result()
    k = int(res.get_counts().get(str(1 - b), 0))
    return {"b": b, "gamma": g, "lambda": lam, "p_u": float(q.p_unprotected(g, lam)), "exact": p_exact,
            "exact_minus_p_u": p_exact - float(q.p_unprotected(g, lam)), "sampled_flips": k, "shots": shots,
            "sampled": k / shots, "seed_simulator": seed}


def run_check1(shots: int, gammas=GAMMAS):
    pts = []
    for (ig, g), (il, lam), b in itertools.product(enumerate(gammas), enumerate(LAMBDAS_1), (0, 1)):
        pts.append(check1_point(b, g, lam, shots, aer_seed(SEED1, ig, il, b)))
    conf = 1 - 0.05 / len(pts)
    for p in pts:
        lo, hi = cp(p["sampled_flips"], shots, conf)
        p.update(ci_bonf_low=lo, ci_bonf_high=hi, exact_pass=abs(p["exact_minus_p_u"]) <= 1e-9,
                 sampled_pass=lo <= p["p_u"] <= hi)
    return {"points": pts, "bonferroni_conf": conf, "pass": all(p["exact_pass"] and p["sampled_pass"] for p in pts)}


# ---------------------------------------------------------------- check 2 / 4 (144 qubits, Pauli noise)


def code144():
    Hx, Hz = q.bb_code()
    Lx, Lz = q.logical_operators(Hx, Hz)
    return Hx, Hz, Lx, Lz


def plus_circuit(Lz: np.ndarray, m: np.ndarray, g: float):
    """|+>^n, Z on the support of m.Lz, twirled Pauli noise on every qubit (none if g = 0), X-basis measurement."""
    n = Lz.shape[1]
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for i in np.flatnonzero((m.astype(np.int64) @ Lz) % 2):
        qc.z(int(i))
    if g > 0:
        err = twirl_error(g)
        for i in range(n):
            qc.append(err, [i])
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def sample_outcomes(Lz, g, runs, shots_per_run, seed, key, readout_q: float = 0.0):
    """runs x shots_per_run X-basis outcomes, a fresh random 12-bit message per run.
    Returns (outcomes, messages per shot, seeds)."""
    nm = None
    if readout_q > 0:
        nm = NoiseModel()
        nm.add_all_qubit_readout_error(ReadoutError([[1 - readout_q, readout_q], [readout_q, 1 - readout_q]]))
    sim = AerSimulator(method="stabilizer", noise_model=nm)
    rng = np.random.default_rng([seed, *key])
    X, M, seeds = [], [], []
    for r in range(runs):
        m = rng.integers(0, 2, Lz.shape[0]).astype(np.uint8)
        s = aer_seed(seed, *key, r)
        res = sim.run(plus_circuit(Lz, m, g), shots=shots_per_run, memory=True, seed_simulator=s).result()
        X.append(memory_bits(res, Lz.shape[1])); M.append(np.repeat(m[None], shots_per_run, 0)); seeds.append(s)
    return np.concatenate(X), np.concatenate(M), seeds


def decode_outcomes(Hx, Lx, X, M, prior, settings, workers):
    """Decode raw X-basis outcomes with the main simulation's BP+OSD path. decode_flips returns Lx(x + guess) as a
    bit mask, i.e. the decoded message; compare with the sent message."""
    dec, conv = q.decode_flips(Hx, Lx, X, prior, settings, workers=workers, chunk=10_000)
    w = (1 << np.arange(Lx.shape[0])).astype(np.uint16)
    sent = (M.astype(np.uint16) @ w).astype(np.uint16)
    wrong = dec ^ sent
    return wrong, conv


def decoder_settings():
    return json.load(open(ROOT / "results" / "qldpc" / "decoder_sensitivity.json"))["final_settings"]


def pool_entry(g: float):
    for f in ("pl_curve.json", "pl_curve_low_gamma.json"):
        d = json.load(open(ROOT / "results" / "qldpc" / f))["results"]
        for e in d.values():
            if abs(e["gamma"] - g) < 1e-12 and e["lambda"] == 0:
                return e["P_L_z"]
    raise KeyError(g)


def check2_noiseless(Hx, Lx, Lz, shots, settings):
    X, M, seeds = sample_outcomes(Lz, 0.0, 1, shots, SEED2, (999,))
    syn_zero = not ((X.astype(np.int64) @ Hx.T.astype(np.int64)) % 2).any()
    wrong, _ = decode_outcomes(Hx, Lx, X, M, 1e-3, settings, 1)
    return {"shots": shots, "all_syndromes_zero": bool(syn_zero), "all_messages_correct": bool((wrong == 0).all()),
            "seed_simulator": seeds, "pass": bool(syn_zero and (wrong == 0).all())}


def check2_point(Hx, Lx, Lz, g, ig, runs, shots_per_run, settings, workers, batch_runs=10):
    n = Hx.shape[1]
    prior = q.p_z_type(g)
    fails = 0; bitfl = 0; shots = 0; conv = 0
    zcount = np.zeros(n, np.int64); seeds = []
    for start in range(0, runs, batch_runs):
        nr = min(batch_runs, runs - start)
        X, M, s = sample_outcomes(Lz, g, nr, shots_per_run, SEED2, (ig, start))
        seeds += s
        E = X ^ ((M.astype(np.int64) @ Lz) % 2).astype(np.uint8)     # Z-type error pattern (outcome flips)
        zcount += E.sum(0, dtype=np.int64)
        wrong, c = decode_outcomes(Hx, Lx, X, M, prior, settings, workers)
        fails += int((wrong != 0).sum()); bitfl += int(q.popcount16(wrong).sum()); conv += int(c.sum())
        shots += len(X)
    pz = prior
    lo, hi = cp(fails, shots) if fails else (0.0, 1 - 0.05 ** (1 / shots))
    pool = pool_entry(g)
    _, fisher_p = fisher_exact([[fails, shots - fails], [pool["failures"], pool["shots"] - pool["failures"]]])
    overlap = lo <= pool["ci95_high"] and pool["ci95_low"] <= hi
    tot = int(zcount.sum()); qlo, qhi = cp(tot, shots * n)
    conf_q = 1 - 0.05 / (n * 2)
    per_q = [cp(int(c), shots, conf_q) for c in zcount]
    per_q_ok = [lo_ <= pz <= hi_ for lo_, hi_ in per_q]
    return {"gamma": g, "shots": shots, "runs": runs, "shots_per_run": shots_per_run, "prior": prior,
            "P_L": fails / shots, "failures": fails, "ci95_low": lo, "ci95_high": hi,
            "per_bit_flip_rate": bitfl / (12 * shots), "bp_converged_share": conv / shots,
            "pool": pool, "fisher_p": float(fisher_p), "ci_overlap": bool(overlap),
            "pass_PL": bool(fisher_p >= 0.05 and overlap),
            "pZ_plus_pY": pz, "z_rate_pooled": tot / (shots * n), "z_rate_ci95": [qlo, qhi],
            "pass_z_pooled": bool(qlo <= pz <= qhi), "per_qubit_min": float(zcount.min() / shots),
            "per_qubit_max": float(zcount.max() / shots), "per_qubit_bonferroni_conf": conf_q,
            "per_qubit_outside": int(np.sum(~np.array(per_q_ok))), "pass_z_per_qubit": bool(all(per_q_ok)),
            "seed_simulator_first_last": [seeds[0], seeds[-1]]}


def run_check2(runs, shots_per_run, workers, gammas=(0.08, 0.12), noiseless_shots=1000):
    Hx, Hz, Lx, Lz = code144()
    settings = decoder_settings()
    out = {"decoder": settings, "noiseless": check2_noiseless(Hx, Lx, Lz, noiseless_shots, settings), "points": []}
    for g in gammas:
        t = time.time()
        p = check2_point(Hx, Lx, Lz, g, GAMMAS.index(g), runs, shots_per_run, settings, workers)
        p["seconds"] = time.time() - t
        out["points"].append(p)
        print(f"check 2 gamma={g}: P_L {p['P_L']:.3e} ({p['failures']}) vs pool {p['pool']['value']:.3e}; "
              f"Fisher p {p['fisher_p']:.3f}; z-rate {p['z_rate_pooled']:.5f} vs {p['pZ_plus_pY']:.5f}", flush=True)
    out["pass"] = out["noiseless"]["pass"] and all(p["pass_PL"] and p["pass_z_pooled"] and p["pass_z_per_qubit"]
                                                   for p in out["points"])
    return out


# ---------------------------------------------------------------- check 3 (small codes, exact)


def steane():
    H = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], np.uint8)
    return H.copy(), H.copy()


def surface9():
    """Distance-3 rotated surface code on a 3x3 grid (qubit = 3 r + c)."""
    Hx = np.zeros((4, 9), np.uint8); Hz = np.zeros((4, 9), np.uint8)
    for k, s in enumerate([[0, 1, 3, 4], [4, 5, 7, 8], [1, 2], [6, 7]]):
        Hx[k, s] = 1
    for k, s in enumerate([[1, 2, 4, 5], [3, 4, 6, 7], [0, 3], [5, 8]]):
        Hz[k, s] = 1
    return Hx, Hz


SMALL_CODES = {"[[7,1,3]] Steane": steane, "[[9,1,3]] rotated surface": surface9}


def all_bits(n):
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)     # row idx: bit q = qubit q (Qiskit order)


def min_weight_table(Hx):
    """Syndrome (as integer) -> minimum-weight Z-type error; ties broken by the smallest error index."""
    n = Hx.shape[1]
    E = all_bits(n)
    syn = ((E.astype(np.int64) @ Hx.T) % 2) @ (1 << np.arange(Hx.shape[0]))
    wt = E.sum(1)
    order = np.lexsort((np.arange(len(E)), wt))                       # by weight, then index
    table = {}
    for i in order:
        table.setdefault(int(syn[i]), E[i])
    return table


def z_distance(Hx, Lx):
    E = all_bits(Hx.shape[1])
    ok = (~((E.astype(np.int64) @ Hx.T) % 2).any(1)) & ((E.astype(np.int64) @ Lx.T) % 2).any(1)
    return int(E[ok].sum(1).min())


def logical_plus(Hx, Lx, Lz, minus=False):
    """|+>_L (or |->_L): uniform superposition over span(rows of Hx, Lx) in the Z basis; |->_L adds phase (-1)^{Lz.s}."""
    G = np.vstack([Hx, Lx]).astype(np.int64)
    n = Hx.shape[1]
    span = set()
    for c in itertools.product((0, 1), repeat=len(G)):
        span.add(tuple((np.array(c) @ G) % 2))
    psi = np.zeros(2 ** n, complex)
    for s in span:
        s = np.array(s)
        idx = int(s @ (1 << np.arange(n)))
        psi[idx] = (-1) ** int((Lz[0] @ s) % 2) if minus else 1.0
    return psi / np.linalg.norm(psi)


def pauli_expectation(psi, n, xs, zs):
    """<psi| X^xs Z^zs |psi> for bit vectors xs, zs (Qiskit index order)."""
    idx = np.arange(2 ** n)
    B = all_bits(n)
    phase = (-1.0) ** ((B.astype(np.int64) @ zs) % 2)
    flip = idx ^ int(np.asarray(xs) @ (1 << np.arange(n)))
    v = np.zeros_like(psi); v[flip] = phase * psi                     # X^xs Z^zs |psi>
    return float(np.real(np.vdot(psi, v)))


def failure_from_probs(probs, Hx, Lx, table, m):
    B = all_bits(Hx.shape[1])
    syn = ((B.astype(np.int64) @ Hx.T) % 2) @ (1 << np.arange(Hx.shape[0]))
    G = np.array([table[int(s)] for s in syn])
    dec = ((B ^ G).astype(np.int64) @ Lx.T) % 2
    return float(probs[(dec[:, 0] != m)].sum())


def analytic_twirled(Hx, Lx, table, p):
    """Exact failure under independent Bernoulli(p) Z-type errors (sum over all 2^n patterns)."""
    E = all_bits(Hx.shape[1])
    w = E.sum(1)
    pr = p ** w * (1 - p) ** (Hx.shape[1] - w)
    return failure_from_probs(pr, Hx, Lx, table, 0)


def exact_probs(psi, n, err):
    qc = QuantumCircuit(n)
    rho = np.outer(psi, psi.conj())
    qc.set_density_matrix(rho)
    if err is not None:
        for i in range(n):
            qc.append(err, [i])
    qc.h(range(n))
    qc.save_probabilities()
    r = AerSimulator(method="density_matrix").run(qc).result()
    return np.asarray(r.data(0)["probabilities"])


def run_check3(gammas=GAMMAS):
    out = {"codes": {}}
    allpass = True
    for name, f in SMALL_CODES.items():
        Hx, Hz = f()
        Lx, Lz = q.logical_operators(Hx, Hz)
        n = Hx.shape[1]
        table = min_weight_table(Hx)
        info = {"n": n, "k": int(Lx.shape[0]), "rank_Hx": q.gf2_rank(Hx), "rank_Hz": q.gf2_rank(Hz),
                "commute": not ((Hx.astype(int) @ Hz.T) % 2).any(), "z_distance": z_distance(Hx, Lx),
                "x_distance": z_distance(Hz, Lz), "Lx": Lx.tolist(), "Lz": Lz.tolist(), "points": []}
        for minus in (False, True):
            psi = logical_plus(Hx, Lx, Lz, minus)
            ev = [pauli_expectation(psi, n, h, np.zeros(n, int)) for h in Hx] + \
                 [pauli_expectation(psi, n, np.zeros(n, int), h) for h in Hz] + \
                 [(-1 if minus else 1) * pauli_expectation(psi, n, Lx[0], np.zeros(n, int))]
            info["state_check_" + ("minus" if minus else "plus")] = float(max(abs(np.array(ev) - 1)))
        info["noiseless_failure"] = failure_from_probs(exact_probs(logical_plus(Hx, Lx, Lz), n, None), Hx, Lx, table, 0)
        for g in gammas:
            row = {"gamma": g, "p_u": float(q.p_unprotected(g))}
            for minus in (False, True):
                psi = logical_plus(Hx, Lx, Lz, minus); m = int(minus)
                a = failure_from_probs(exact_probs(psi, n, amplitude_damping_error(g)), Hx, Lx, table, m)
                b = failure_from_probs(exact_probs(psi, n, twirl_error(g)), Hx, Lx, table, m)
                key = "minus" if minus else "plus"
                row.update({f"real_{key}": a, f"twirled_{key}": b, f"diff_{key}": a - b,
                            f"rel_diff_{key}": (a - b) / b if b > 0 else None})
            row["twirled_analytic"] = analytic_twirled(Hx, Lx, table, q.p_z_type(g))
            row["twirled_vs_analytic"] = row["twirled_plus"] - row["twirled_analytic"]
            info["points"].append(row)
        info["pass_internal"] = bool(info["state_check_plus"] <= 1e-12 and info["state_check_minus"] <= 1e-12
                                     and abs(info["noiseless_failure"]) <= 1e-12
                                     and all(abs(r["twirled_vs_analytic"]) <= 1e-10 for r in info["points"]))
        allpass &= info["pass_internal"]
        out["codes"][name] = info
        print(f"check 3 {name}: internal pass {info['pass_internal']}", flush=True)
    out["pass_internal"] = bool(allpass)
    return out


# ---------------------------------------------------------------- check 4


def run_check4(runs, shots_per_run, unprot_shots, workers, gammas=GAMMAS, qs=QS):
    Hx, Hz, Lx, Lz = code144()
    settings = decoder_settings()
    pts = []
    npts = len(gammas) * len(qs)
    conf_b = 1 - 0.05 / npts
    for (ig, g), (iq, qq) in itertools.product(enumerate(gammas), enumerate(qs)):
        t = time.time()
        # unprotected bit: real channel + readout error, density matrix, sampled shots
        nm = NoiseModel(); nm.add_all_qubit_readout_error(ReadoutError([[1 - qq, qq], [qq, 1 - qq]]))
        sim = AerSimulator(method="density_matrix", noise_model=nm)
        su = aer_seed(SEED4, ig, iq, 0)
        cu = sim.run(check1_circuit(0, g, 0.0, True), shots=unprot_shots, seed_simulator=su).result().get_counts()
        ku = int(cu.get("1", 0))
        pu = float(q.p_unprotected(g)); exp_u = pu * (1 - qq) + (1 - pu) * qq
        ulo, uhi = cp(ku, unprot_shots, conf_b)
        # code
        X, M, seeds = sample_outcomes(Lz, g, runs, shots_per_run, SEED4, (ig, iq, 1), readout_q=qq)
        E = X ^ ((M.astype(np.int64) @ Lz) % 2).astype(np.uint8)
        p = q.p_z_type(g); peff = p * (1 - qq) + (1 - p) * qq
        tot = int(E.sum()); n = E.size
        zlo, zhi = cp(tot, n); blo, bhi = cp(tot, n, conf_b)
        row = {"gamma": g, "q": qq, "shots": len(X), "p_zy": p, "p_eff": peff,
               "unprotected_flips": ku, "unprotected_shots": unprot_shots, "unprotected_rate": ku / unprot_shots,
               "unprotected_expected": exp_u, "unprotected_ci_bonf": [ulo, uhi],
               "pass_unprotected": bool(ulo <= exp_u <= uhi),
               "outcome_flip_rate": tot / n, "outcome_flip_ci95": [zlo, zhi], "outcome_flip_ci_bonf": [blo, bhi],
               "in_ci95": bool(zlo <= peff <= zhi), "in_ci_bonf": bool(blo <= peff <= bhi),
               "seed_simulator_first_last": [seeds[0], seeds[-1]], "seed_unprotected": su}
        for label, prior in (("told", peff), ("not_told", p)):
            wrong, conv = decode_outcomes(Hx, Lx, X, M, prior, settings, workers)
            k = int((wrong != 0).sum())
            lo, hi = cp(k, len(X)) if k else (0.0, 1 - 0.05 ** (1 / len(X)))
            row[f"P_L_{label}"] = k / len(X); row[f"failures_{label}"] = k
            row[f"ci95_{label}"] = [lo, hi]; row[f"bp_converged_{label}"] = float(conv.mean())
        row["seconds"] = time.time() - t
        pts.append(row)
        print(f"check 4 gamma={g} q={qq}: P_L told {row['P_L_told']:.3e} not told {row['P_L_not_told']:.3e}; "
              f"flip {row['outcome_flip_rate']:.5f} vs {peff:.5f}; {row['seconds']:.0f} s", flush=True)
    misses = [r for r in pts if not r["in_ci95"]]
    passed = all(r["pass_unprotected"] for r in pts) and len(misses) <= 1 and all(r["in_ci_bonf"] for r in pts)
    return {"points": pts, "decoder": settings, "bonferroni_conf": conf_b, "misses_95": len(misses),
            "pass": bool(passed)}


# ---------------------------------------------------------------- report


def versions():
    import ldpc
    import scipy
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    return {"python": platform.python_version(), "qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
            "ldpc": getattr(ldpc, "__version__", "2.4.1"), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "conda_env": sys.prefix, "git_commit": commit}


def e(x):
    return f"{x:.3e}"


def write_md(res, path):
    L = ["# Qiskit Aer cross-check of the channel and code simulation\n",
         "Generated by `PYTHONPATH=src \"$QMIT_AER_PYTHON\" scripts/aer_check.py` in the separate "
         "conda env `qmit-aer`. Rules and tolerances were fixed before running (IMPLEMENTATION_LOG.md, \"Qiskit Aer "
         "cross-check\"). No images and no test sets were used; the main simulation, its pools and seeds were not "
         "changed.\n",
         "## Versions\n", "| Item | Value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in res["versions"].items()]
    L += ["", f"Seeds (new): check 1 {SEED1}, check 2 {SEED2}, check 4 {SEED4}; check 3 exact (no randomness). Per Aer "
          "run: `seed_simulator = SeedSequence([seed, i, j, ...]).generate_state(1)[0]`; messages "
          "`default_rng([seed, ...])`.\n"]
    if "check1" in res:
        c = res["check1"]
        L += ["## Check 1: unprotected bit, real (Kraus) channel\n",
              "One qubit, H|b>, amplitude damping (gamma) then phase damping (lambda), not twirled, H, measure. Exact: "
              "`density_matrix` + `save_probabilities`. Sampled: `statevector` method (Kraus operators sampled per "
              f"shot), {c['points'][0]['shots']:,} shots per point. Tolerance: exact within 1e-9 of p_u; p_u inside the "
              f"sampled Clopper–Pearson interval at confidence {c['bonferroni_conf']:.5f} (Bonferroni, 32 points).\n",
              "| lambda | gamma | p_u (formula) | exact, b=0 | exact, b=1 | max abs(exact − p_u) | sampled b=0 (flips) "
              "| sampled b=1 (flips) | pass |", "|---|---|---|---|---|---|---|---|---|"]
        pts = c["points"]
        for lam in LAMBDAS_1:
            for g in sorted({p["gamma"] for p in pts}):
                p0 = next(p for p in pts if p["gamma"] == g and p["lambda"] == lam and p["b"] == 0)
                p1 = next(p for p in pts if p["gamma"] == g and p["lambda"] == lam and p["b"] == 1)
                L.append(f"| {lam:g} | {g:g} | {p0['p_u']:.6f} | {p0['exact']:.6f} | {p1['exact']:.6f} | "
                         f"{max(abs(p0['exact_minus_p_u']), abs(p1['exact_minus_p_u'])):.1e} | "
                         f"{p0['sampled']:.5f} ({p0['sampled_flips']:,}) | {p1['sampled']:.5f} ({p1['sampled_flips']:,})"
                         f" | {'pass' if all(x['exact_pass'] and x['sampled_pass'] for x in (p0, p1)) else 'FAIL'} |")
        L += ["", f"**Check 1: {'PASS' if c['pass'] else 'FAIL'}.**\n"]
    if "check2" in res:
        c = res["check2"]
        nl = c["noiseless"]
        L += ["## Check 2: [[144,12,12]] code, twirled channel, Aer stabilizer method\n",
              "All 144 qubits in |+>, Z on the support of m·Lz for a random 12-bit message m (fresh per run of "
              f"{c['points'][0]['shots_per_run']:,} shots), `pauli_error` with pX = pY = gamma/4 and pZ from the "
              "formula on every qubit, X-basis measurement. Syndrome Hx·x, decoded with `ldpc.BpOsdDecoder` "
              f"{c['decoder']}, prior pZ + pY (as the pools); decoded message Lx·(x + guess) compared with m. "
              "Tolerance: Fisher exact p ≥ 0.05 against the pool and overlapping 95% Clopper–Pearson intervals; "
              "pZ + pY inside the 95% interval of the pooled per-qubit Z-type rate and inside every qubit's own "
              "interval at confidence 1 − 0.05/288.\n",
              f"Noiseless run ({nl['shots']:,} shots): all syndromes zero = {nl['all_syndromes_zero']}, all messages "
              f"correct = {nl['all_messages_correct']}.\n",
              "| gamma | shots | Aer P_L [95% CI] (failures) | Pool P_L [95% CI] (failures / shots) | Fisher p | "
              "pZ + pY | Aer Z-type rate per qubit [95% CI] | per-qubit range | qubits outside | BP converged | pass |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in c["points"]:
            po = p["pool"]
            ok = p["pass_PL"] and p["pass_z_pooled"] and p["pass_z_per_qubit"]
            L.append(f"| {p['gamma']:g} | {p['shots']:,} | {e(p['P_L'])} [{e(p['ci95_low'])}, {e(p['ci95_high'])}] "
                     f"({p['failures']:,}) | {e(po['value'])} [{e(po['ci95_low'])}, {e(po['ci95_high'])}] "
                     f"({po['failures']:,} / {po['shots']:,}) | {p['fisher_p']:.3f} | {p['pZ_plus_pY']:.6f} | "
                     f"{p['z_rate_pooled']:.6f} [{p['z_rate_ci95'][0]:.6f}, {p['z_rate_ci95'][1]:.6f}] | "
                     f"{p['per_qubit_min']:.5f}–{p['per_qubit_max']:.5f} | {p['per_qubit_outside']} | "
                     f"{p['bp_converged_share']:.4f} | {'pass' if ok else 'FAIL'} |")
        L += ["", f"**Check 2: {'PASS' if c['pass'] else 'FAIL'}.**\n"]
    if "check3" in res:
        c = res["check3"]
        L += ["## Check 3: real vs twirled damping on small codes (exact). SMALL-CODE CHECK ONLY\n",
              "**This is a small-code check only.** The real amplitude-damping channel is not a Pauli channel, so it "
              "cannot be simulated on 144 qubits with the stabilizer method; the 144-qubit results rest on the twirl. "
              "Here the true encoded state is used: logical |+> built exactly (uniform superposition over the span of "
              "the X checks and Lx), (a) real amplitude damping (Kraus, `amplitude_damping_error`) or (b) its twirl "
              "(`pauli_error`) on every qubit, lambda = 0, H on every qubit, exact outcome probabilities "
              "(`density_matrix`, `save_probabilities`), exact minimum-weight decoder of Z-type errors (full syndrome "
              "table, ties to the smallest error index), failure probability summed over all 2^n outcomes. No "
              "sampling. No pass/fail on the gap; internal checks: state stabilisers and Lx = +1 within 1e-12, (b) "
              "equal to a direct sum over independent Bernoulli(pZ + pY) errors within 1e-10, zero failure without "
              "noise.\n"]
        for name, info in c["codes"].items():
            L += [f"### {name} (n = {info['n']}, k = {info['k']}, Z-distance {info['z_distance']}, X-distance "
                  f"{info['x_distance']})\n",
                  f"Internal checks: state {max(info['state_check_plus'], info['state_check_minus']):.1e}; noiseless "
                  f"failure {info['noiseless_failure']:.1e}; max |(b) − direct sum| "
                  f"{max(abs(r['twirled_vs_analytic']) for r in info['points']):.1e} → "
                  f"{'pass' if info['pass_internal'] else 'FAIL'}.\n",
                  "| gamma | (a) real, logical \\|+> | (b) twirled, \\|+> | (a) − (b) | (a)/(b) − 1 | (a) real, \\|-> | "
                  "(b) twirled, \\|-> | (a) − (b), \\|-> |", "|---|---|---|---|---|---|---|---|"]
            for r in info["points"]:
                rel = f"{r['rel_diff_plus']:+.3f}" if r["rel_diff_plus"] is not None else "–"
                L.append(f"| {r['gamma']:g} | {e(r['real_plus'])} | {e(r['twirled_plus'])} | {r['diff_plus']:+.2e} | "
                         f"{rel} | {e(r['real_minus'])} | {e(r['twirled_minus'])} | {r['diff_minus']:+.2e} |")
            L.append("")
    if "check4" in res:
        c = res["check4"]
        p0 = c["points"][0]
        L += ["## Check 4 (optional, code level only): imperfect X-basis readout\n",
              "Each measured bit flips with probability q (`ReadoutError`, `NoiseModel.add_all_qubit_readout_error`). "
              f"Code: twirled channel, stabilizer method, {p0['shots']:,} shots per point, each sample decoded twice: "
              "decoder **told** q (prior p_eff = p(1 − q) + (1 − p)q, p = pZ + pY) and **not told** (prior p). "
              f"Unprotected bit: real channel + readout error, density matrix, {p0['unprotected_shots']:,} sampled "
              "shots; expected p_u(1 − q) + (1 − p_u)q. Tolerance: expected unprotected rate inside the Bonferroni "
              f"interval (confidence {c['bonferroni_conf']:.5f}); code outcome-flip rate: p_eff inside the 95% interval "
              "at every point, with at most one miss that stays inside the Bonferroni interval. No reference value "
              "exists for P_L. No images were sent with these settings.\n",
              "| gamma | q | unprotected flip rate (expected) | p_eff | code outcome-flip rate | P_L, decoder told q "
              "[95% CI] (failures) | P_L, decoder not told [95% CI] (failures) | pass |",
              "|---|---|---|---|---|---|---|---|"]
        for r in c["points"]:
            ok = r["pass_unprotected"] and r["in_ci_bonf"]
            L.append(f"| {r['gamma']:g} | {r['q']:g} | {r['unprotected_rate']:.5f} ({r['unprotected_expected']:.5f}) | "
                     f"{r['p_eff']:.5f} | {r['outcome_flip_rate']:.5f}{'' if r['in_ci95'] else ' (outside 95%)'} | "
                     f"{e(r['P_L_told'])} [{e(r['ci95_told'][0])}, {e(r['ci95_told'][1])}] ({r['failures_told']:,}) | "
                     f"{e(r['P_L_not_told'])} [{e(r['ci95_not_told'][0])}, {e(r['ci95_not_told'][1])}] "
                     f"({r['failures_not_told']:,}) | {'pass' if ok else 'FAIL'} |")
        L += ["", f"**Check 4: {'PASS' if c['pass'] else 'FAIL'}** ({c['misses_95']} of {len(c['points'])} points "
              "outside the 95% interval for the outcome-flip rate).\n"]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sm = a.smoke
    sfx = "_smoke" if sm else ""
    jpath = ROOT / "results" / f"aer_check{sfx}.json"
    res = json.load(open(jpath)) if jpath.exists() else {}
    res["versions"] = versions()
    t0 = time.time()
    if 1 in a.checks:
        res["check1"] = run_check1(2_000 if sm else 100_000, GAMMAS[-2:] if sm else GAMMAS)
        print(f"check 1 pass: {res['check1']['pass']}", flush=True)
    if 2 in a.checks:
        res["check2"] = run_check2(2 if sm else 100, 1_000 if sm else 10_000, a.workers)
        print(f"check 2 pass: {res['check2']['pass']}", flush=True)
    if 3 in a.checks:
        res["check3"] = run_check3(GAMMAS[-2:] if sm else GAMMAS)
    if 4 in a.checks:
        res["check4"] = run_check4(1 if sm else 10, 1_000 if sm else 10_000, 2_000 if sm else 100_000, a.workers,
                                   GAMMAS[-1:] if sm else GAMMAS, QS)
        print(f"check 4 pass: {res['check4']['pass']}", flush=True)
    res["seconds_last_call"] = time.time() - t0
    jpath.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    write_md(res, ROOT / "results" / f"aer_check{sfx}.md")


if __name__ == "__main__":
    main()
