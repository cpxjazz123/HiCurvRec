import sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import caci  # noqa: E402
from model import RQVAE  # noqa: E402


def tiny_model():
    config = SimpleNamespace(hidden_sizes=(16,), codebook_dim=8, dropout=0.0,
                             codebook_num=2, codebook_size=(16, 16), vq_type="vq",
                             beta=0.25, sk_epsilon=0.003, sk_iters=5)
    return RQVAE(config, in_dim=8)


def calibration(n=64, c=None):
    rng = np.random.default_rng(3)
    return {"raw": rng.standard_normal((n, 32)), "curvatures": np.asarray(c if c is not None else [0.4, -0.9, 0.2, 1.1]),
            "block_scales": np.array([1.0, 0.7, 1.5, 0.4]), "valid": np.ones(n, dtype=bool)}


def centers(model):
    return [layer.get_code_embs().detach().clone() for layer in model.rq.vq_layers]


def test_zero_gamma_keeps_baseline_codebook_bitwise():
    torch.manual_seed(1)
    model = tiny_model()
    x = torch.randn(64, 8)
    model.init_codebook(x)
    before = centers(model)
    cal = calibration(c=[0.4, -0.9, 0.2, 1.1])
    info = caci.apply_initial_codebook(model, x, cal, gamma=0.0)
    assert info["degenerate"]
    for old, new in zip(before, centers(model)):
        assert torch.equal(old, new)
