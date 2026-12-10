"""Issue #1039: the differentiable kernel has non-zero gradients in c and raw."""
import sys
from pathlib import Path
import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import calk  # noqa: E402


def test_gradcheck_in_curvature_and_raw():
    rng = np.random.default_rng(14)
    raw = torch.tensor(rng.standard_normal((16, 32)), dtype=torch.float64, requires_grad=True)
    c = torch.tensor([0.4, -0.9, 0.2, 1.1], dtype=torch.float64, requires_grad=True)
    scales = torch.tensor([1.0, 0.7, 1.5, 0.4], dtype=torch.float64)
    valid = torch.ones(16, dtype=torch.bool)
    with torch.no_grad():
        units = raw.reshape(16, 4, 8).norm(dim=2) / scales
        median = units.median(dim=0).values
        sample = (units - median).norm(dim=1)
        stats = (median, sample.median(),
                 (torch.quantile(sample, 0.75) - torch.quantile(sample, 0.25)) / 1.349)
    assert torch.autograd.gradcheck(
        lambda r, k: calk.torch_weights(r, k, scales, valid, stats=stats),
        (raw, c), eps=1e-6, atol=1e-4,
    )
    grads = torch.autograd.grad(calk.torch_weights(raw, c, scales, valid, stats=stats).sum(),
                                (raw, c))
    assert grads[0].norm() > 1e-8 and grads[1].norm() > 1e-8
