"""The final capture script must reproduce the Stage 5 (BRISC) and Stage 6b (RSNA) capture values exactly."""
import importlib.util

import pytest

from qmit.utils import OUTPUTS, ROOT

NEEDED = [OUTPUTS / "importance" / "brisc3_test.npz", OUTPUTS / "importance" / "rsna_128_test.npz"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the Stage 4 / 6b importance files")
def test_final_capture_reproduces_old_values():
    sp = importlib.util.spec_from_file_location("final_capture", ROOT / "scripts" / "final_capture.py")
    fc = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(fc)
    res = {ds: fc.capture(ds)[0] for ds in ("brisc3", "rsna")}
    rows, bad = fc.check(res)
    assert len(rows) == 300
    assert bad == 0, [r for r in rows if not r[5]]
    # the values quoted in the paper, Section 6.3 (rho = 0.1)
    b, r = res["brisc3"], res["rsna"]
    assert [round(b[f"rho=0.1/{s}"]["capture_all"]["value"], 3) for s in ("gradcam", "variance", "random", "lesion_only")] \
        == [0.747, 0.024, 0.102, 0.979]
    assert round(b["rho=0.1/variance"]["protected_blocks"]["value"], 1) == 14.4
    assert round(b["rho=0.1/gradcam"]["protected_blocks"]["value"], 1) == 24.2
    assert round(b["rho=0.1/variance"]["mean_B_of_protected_block"]) == 142
    assert round(b["rho=0.1/gradcam"]["mean_B_of_protected_block"]) == 84
    assert [round(r[f"rho=0.1/{s}"]["capture_all"]["value"], 3) for s in ("gradcam", "variance", "random", "lesion_only")] \
        == [0.330, 0.012, 0.100, 0.695]
