"""Table 7 (new cost) must be reproducible exactly from the saved JSON, and must reproduce the old table on the way."""
import importlib.util
import json

import pytest

from qmit.utils import OUTPUTS, RESULTS, ROOT

NEEDED = [OUTPUTS / "importance" / "brisc3_test.npz", OUTPUTS / "importance" / "rsna_128_test.npz",
          RESULTS / "final" / "capture_budget.json"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the importance files and the saved table")
def test_table7_reproduces():
    sp = importlib.util.spec_from_file_location("fcq", ROOT / "scripts" / "final_capture_qubit.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    saved = json.load(open(RESULTS / "final" / "capture_budget.json"))["results"]
    old = json.load(open(m.OLD))["results"]
    PL = m.pl_table()
    for ds in ("brisc3", "rsna"):
        new = m.run(ds, PL, old)          # asserts internally that the old capture is reproduced
        assert json.loads(json.dumps(new)) == saved[ds]
