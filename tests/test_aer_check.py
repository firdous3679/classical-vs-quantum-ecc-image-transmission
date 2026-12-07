"""Small versions of the Qiskit Aer cross-check (scripts/aer_check.py). Needs the separate env `qmit-aer`
(qiskit, qiskit-aer, ldpc 2.4.1); skipped where qiskit-aer is not installed (e.g. the main `qmit` env).

Run (QMIT_AER_PYTHON = the python of the qmit-aer environment, see environment-aer.yml):
  PYTHONPATH=src "$QMIT_AER_PYTHON" -m pytest tests/test_aer_check.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qiskit_aer", reason="needs the qmit-aer environment: set QMIT_AER_PYTHON to its python and run PYTHONPATH=src \"$QMIT_AER_PYTHON\" -m pytest tests/test_aer_check.py")

ROOT = Path(__file__).resolve().parents[1]
_sp = importlib.util.spec_from_file_location("aer_check", ROOT / "scripts" / "aer_check.py")
A = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(A)
q = A.q


@pytest.mark.parametrize("g,lam", [(0.005, 0.0), (0.12, 0.0), (0.08, 0.05)])
@pytest.mark.parametrize("b", [0, 1])
def test_check1_unprotected_bit(g, lam, b):
    p = A.check1_point(b, g, lam, shots=5_000, seed=A.aer_seed(9101, round(1000 * g), b))
    assert abs(p["exact"] - q.p_unprotected(g, lam)) <= 1e-9                 # exact density matrix = formula
    lo, hi = A.cp(p["sampled_flips"], p["shots"], 0.999)                     # trajectories agree with the formula
    assert lo <= p["p_u"] <= hi


@pytest.fixture(scope="module")
def code():
    return A.code144()


def test_check2_noiseless(code):
    Hx, Hz, Lx, Lz = code
    r = A.check2_noiseless(Hx, Lx, Lz, 200, A.decoder_settings())
    assert r["all_syndromes_zero"] and r["all_messages_correct"]


def test_check2_small(code):
    Hx, Hz, Lx, Lz = code
    g = 0.12
    X, M, _ = A.sample_outcomes(Lz, g, runs=2, shots_per_run=1_000, seed=9102, key=(0,))
    E = X ^ ((M.astype(np.int64) @ Lz) % 2).astype(np.uint8)
    lo, hi = A.cp(int(E.sum(dtype=np.int64)), E.size, 0.999)
    assert lo <= q.p_z_type(g) <= hi                                         # per-qubit Z-type rate = pZ + pY
    wrong, _ = A.decode_outcomes(Hx, Lx, X, M, q.p_z_type(g), A.decoder_settings(), 1)
    assert (wrong != 0).mean() < 0.02                                        # pools: P_L = 1.6e-3 at gamma 0.12
    # decoded failures depend only on the error pattern: decoding E (message 0) gives the same failures
    wrong0, _ = A.decode_outcomes(Hx, Lx, E, np.zeros_like(M), q.p_z_type(g), A.decoder_settings(), 1)
    assert np.array_equal(wrong, wrong0)


def test_check3_xbasis_twirl_identity():
    """Steane code, exact: X-basis outcome statistics are identical under real damping and its twirl."""
    Hx, Hz = A.steane()
    Lx, Lz = q.logical_operators(Hx, Hz)
    psi = A.logical_plus(Hx, Lx, Lz)
    from qiskit_aer.noise import amplitude_damping_error
    pa = A.exact_probs(psi, 7, amplitude_damping_error(0.12))
    pb = A.exact_probs(psi, 7, A.twirl_error(0.12))
    assert np.abs(pa - pb).max() < 1e-12
    table = A.min_weight_table(Hx)
    assert abs(A.failure_from_probs(pb, Hx, Lx, table, 0) - A.analytic_twirled(Hx, Lx, table, q.p_z_type(0.12))) < 1e-10
