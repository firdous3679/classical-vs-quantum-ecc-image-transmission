"""Skip tests that read a dataset when that dataset is not present (a fresh clone has no datasets/ folder).

The datasets cannot be redistributed; see README.md, section "Datasets". With the datasets in place every test runs.
"""
import pytest

from qmit.utils import DATASETS

NEEDS = {  # dataset folder -> substrings of test node ids that read it
    "pneumoniamnist": ["test_data.py::test_pneumonia", "test_jpegblocks.py::test_noise_free_decode_equals_reference_on_pneumoniamnist"],
    "brisc2025": ["test_data.py::test_brisc"],
    "rsna-pneumonia": ["test_rsna.py::"],
}


def pytest_collection_modifyitems(config, items):
    for folder, keys in NEEDS.items():
        if (DATASETS / folder).exists():
            continue
        mark = pytest.mark.skip(reason=f"needs datasets/{folder} (not redistributable; see README.md)")
        for item in items:
            if any(k in item.nodeid for k in keys):
                item.add_marker(mark)
