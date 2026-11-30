import numpy as np
import pytest
import torch

from qmit.importance.blocks import block_weights, normalise_max, variance_map
from qmit.importance.gradcam import SenderGradCAM
from qmit.models.nets import build_model


def test_block_weights_mean_and_max():
    m = np.zeros((1, 16, 16)); m[0, :8, :8] = 1.0; m[0, 8, 8] = 0.64
    w = block_weights(m)
    assert w.shape == (1, 2, 2)
    np.testing.assert_allclose(w[0], [[1.0, 0.0], [0.0, 0.01]])
    assert block_weights(m, "max")[0, 1, 1] == pytest.approx(0.64)


def test_variance_map_is_blockwise_and_scaled():
    rng = np.random.default_rng(0)
    img = np.full((1, 16, 16), 100, np.uint8)
    img[0, :8, 8:] = rng.integers(0, 256, (8, 8))           # one textured block
    v = variance_map(img)
    assert v.max() == pytest.approx(1.0) and v.min() == 0.0
    assert (v[0, :8, 8:] == 1.0).all() and (v[0, 8:, :] == 0).all()


def test_normalise_max_handles_zero_maps():
    out = normalise_max(np.zeros((2, 4, 4)))
    assert (out == 0).all()


def test_gradcam_refuses_evaluator():
    m = build_model("densenet121", 2, pretrained=False)
    with pytest.raises(ValueError):
        SenderGradCAM(m, "evaluator")


@pytest.mark.parametrize("size,grid", [(64, 8), (128, 16)])
def test_gradcam_grid_is_one_cell_per_block(size, grid):
    m = build_model("resnet18_block_aligned", 3, pretrained=False)
    cam, up, tgt, _ = SenderGradCAM(m, "sender")(torch.rand(2, 1, size, size), out_size=size)
    assert cam.shape == (2, grid, grid) and up.shape == (2, size, size)
    assert (cam >= 0).all()


def test_qubit_cost_and_gain():
    import numpy as np
    from qmit.selection import codewords, corruption_probs, gain, qubit_cost, select_qubit_budget
    B = np.array([1, 12, 13, 24, 87, 142])
    assert codewords(B).tolist() == [1, 1, 2, 2, 8, 12]
    assert qubit_cost(B).tolist() == [143, 132, 275, 264, 1065, 1586]      # 144*ceil(B/12) - B
    eu, ep = corruption_probs(B, 0.01, 1e-4)
    assert np.allclose(eu, 1 - 0.99 ** B) and np.allclose(ep, 1 - (1 - 1e-4) ** codewords(B))
    assert np.allclose(gain(np.ones(6), B, 0.01, 1e-4), eu - ep)
    # budget is respected and the weight rule takes the heaviest block first
    w = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.5])
    s = select_qubit_budget(w, B, 0.3, np.random.default_rng(0), rule="weight")
    assert qubit_cost(B)[s].sum() <= 0.3 * qubit_cost(B).sum() and s[1]
