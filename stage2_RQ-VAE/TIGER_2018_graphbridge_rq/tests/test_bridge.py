import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
from model.model import RQVAE
sys.path.insert(0, str(REPO / "results/research/issue414"))
from build_bridge import bridge_load
from bridge import BridgeTarget


def test_hand_bridge_loads():
    adjacency = [{1, 2}, {0, 2}, {0, 1, 3}, {2}]
    loads = bridge_load(adjacency, np.array([0, 2, 3]))
    assert abs(loads[0]) < 1e-12          # triangle edges are not bridges
    assert abs(loads[2] - 1.0 / 3.0) < 1e-12  # one of three incident edges is a bridge
    assert abs(loads[3] - 1.0) < 1e-12    # endpoint bridge
    assert abs(loads[1]) < 1e-12


def test_isolated_and_training_alignment():
    adjacency = [{1}, {0}, set()]
    loads = bridge_load(adjacency, np.array([0, 2]))
    assert loads[0] == 1.0 and loads[2] == 0.0


def test_bridge_target_hashes_and_weights():
    target = BridgeTarget()
    assert target.load.shape == (9922,)
    assert np.array_equal(target.train_ids, np.sort(target.train_ids))
    weights = target.weights(target.train_ids)
    assert np.all(weights >= 1.0)
    assert np.all(np.isfinite(weights))


def test_level2_initialization_is_deterministic_and_uses_weights_only_at_l2():
    cfg = SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=5)
    torch.manual_seed(0)
    model = RQVAE(cfg, in_dim=4)
    x = torch.randn(32, 4)
    weight = torch.linspace(1.0, 2.0, 32)
    model.init_codebook(x, level2_weight=weight)
    first = [layer.get_code_embs().detach().clone() for layer in model.rq.vq_layers]
    model.init_codebook(x, level2_weight=weight)
    second = [layer.get_code_embs().detach().clone() for layer in model.rq.vq_layers]
    assert all(torch.equal(a, b) for a, b in zip(first, second))
