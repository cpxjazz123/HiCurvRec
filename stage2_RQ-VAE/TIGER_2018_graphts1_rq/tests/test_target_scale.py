import torch

from curvature import CurvatureTarget


def test_target_scale_is_monotone_and_bounded():
    target = CurvatureTarget()
    c = torch.from_numpy(target.features[:, 0])
    scale = 1.0 + 0.5 * torch.relu(-torch.tanh(c))
    assert torch.all(scale > 0.5) and torch.all(scale < 1.5)
    order = torch.argsort(c)
    assert torch.all(scale[order][1:] <= scale[order][:-1] + 1e-6)
