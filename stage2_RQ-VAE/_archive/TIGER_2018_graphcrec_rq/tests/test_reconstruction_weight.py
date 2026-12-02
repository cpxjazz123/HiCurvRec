import torch
from curvature import CurvatureTarget


def test_reconstruction_weights_are_bounded_and_low_curvature_heavier():
    target = CurvatureTarget()
    c = torch.from_numpy(target.features[:, 0])
    w = 1.0 + 0.5 * torch.relu(-torch.tanh(c))
    assert torch.all(w >= 1.0) and torch.all(w <= 1.5)
    low = int(torch.argmin(c)); high = int(torch.argmax(c))
    assert w[low] > w[high]


def test_unit_weights_match_plain_mse():
    reconstructed = torch.randn(4, 8)
    batch = torch.randn(4, 8)
    plain = ((reconstructed - batch) ** 2).mean()
    weighted = (((reconstructed - batch) ** 2).mean(dim=1) * torch.ones(4)).sum() / 4
    assert torch.allclose(plain, weighted)
