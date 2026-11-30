"""Issue #342 deterministic tests of the midpoint auxiliary (hand-computed expected values)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import midpoint  # noqa: E402


def test_midpoint_deviation_known_answers():
    # 1-D line: A=0, M=1, B=0, C=2 (M is the midpoint) -> Delta = 1 + 4/4 - (0 + 4)/2 = 0
    x = torch.tensor([[[0.0], [1.0], [0.0], [2.0]]])
    assert float(midpoint.midpoint_deviation(x)) == 0.0
    # A=0, M=1, B=0, C=4 (M is not the midpoint): 1 + 16/4 - (0 + 16)/2 = 5 - 8 = -3
    x = torch.tensor([[[0.0], [1.0], [0.0], [4.0]]])
    assert float(midpoint.midpoint_deviation(x)) == -3.0
    # 2-D: A=(0,0), M=(1,0), B=(0,1), C=(2,1): 1 + 4/4 - (1 + 5)/2 = 2 - 3 = -1
    x = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]]])
    assert float(midpoint.midpoint_deviation(x)) == -1.0


def test_midpoint_deviation_independent_of_a_when_m_is_the_midpoint():
    rng = np.random.default_rng(0)
    m = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[-1.0, 0.0]])
    c = 2 * m - b
    for _ in range(5):
        a = torch.tensor(rng.normal(size=(1, 2)), dtype=torch.float32)
        x = torch.stack([a, m, b, c], dim=1)
        assert abs(float(midpoint.midpoint_deviation(x))) < 1e-5


def test_normalized_huber_known_answers():
    pred = torch.tensor([0.0, 2.0, -2.0])
    target = torch.zeros(3)
    # Huber(delta=1): 0.5*z^2 for |z|<=1, |z|-0.5 otherwise -> (0 + 1.5 + 1.5)/3 = 1.0
    assert abs(float(midpoint.normalized_huber(pred, target)) - 1.0) < 1e-6


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.encoder = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh())


def _tiny_encoder():
    return _Tiny()


def test_zero_coefficient_adds_nothing(tmp_path):
    data = np.load(TREE.parent.parent / "results/research/issue342/midpoint_342.npz")
    rng = np.random.default_rng(0)
    embeddings = torch.tensor(rng.normal(size=(9922, 3)), dtype=torch.float32)
    aux = midpoint.MidpointAux(TREE.parent.parent, "TIGER_2018_midpoint_rq", embeddings,
                               torch.device("cpu"), 1, 0, coeff=0.0)
    enc = _tiny_encoder()
    for p in enc.parameters():
        p.grad = torch.zeros_like(p)
    aux.step(enc)
    assert all(float(p.grad.abs().sum()) == 0.0 for p in enc.parameters())
    assert aux.last["scale"] == 0.0


def test_gradient_cap_and_fallback(tmp_path):
    data = np.load(TREE.parent.parent / "results/research/issue342/midpoint_342.npz")
    rng = np.random.default_rng(1)
    embeddings = torch.tensor(rng.normal(size=(9922, 3)), dtype=torch.float32)
    aux = midpoint.MidpointAux(TREE.parent.parent, "TIGER_2018_midpoint_rq", embeddings,
                               torch.device("cpu"), 1, 0, coeff=1.0)
    enc = _tiny_encoder()
    for p in enc.parameters():
        p.grad = torch.full_like(p, 1.0)
    before = [p.grad.clone() for p in enc.parameters()]
    stats = aux.step(enc)
    assert 0.0 < stats["scale"] <= 1.0
    # the native norm was large, so the cap must bind
    assert stats["scale"] == pytest.approx(midpoint.AUX_GRAD_CAP * stats["native_grad"] /
                                           stats["aux_grad"], rel=1e-3)
    # the added gradient norm equals scale * aux norm
    delta = sum(float((p.grad - b).pow(2).sum()) for p, b in zip(enc.parameters(), before)) ** 0.5
    assert delta <= midpoint.AUX_GRAD_CAP * stats["native_grad"] + 1e-6
    # the near-zero native fallback: no contribution
    enc2 = _tiny_encoder()
    for p in enc2.parameters():
        p.grad = torch.zeros_like(p)
    stats2 = aux.step(enc2)
    assert stats2["scale"] == 0.0
    assert all(float(p.grad.abs().sum()) == 0.0 for p in enc2.parameters())


def test_data_is_shape_checked():
    with pytest.raises(ValueError):
        midpoint.midpoint_deviation(torch.zeros(2, 3, 4))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_directional_gradient_response():
    # one gradient step along the auxiliary gradient must reduce the SAME batch's auxiliary loss
    rng = np.random.default_rng(7)
    embeddings = torch.tensor(rng.normal(size=(9922, 3)), dtype=torch.float32)
    aux = midpoint.MidpointAux(TREE.parent.parent, "TIGER_2018_midpoint_rq", embeddings,
                               torch.device("cpu"), 1, 0, coeff=1.0)
    enc = _tiny_encoder()
    idx = aux.order[:64].copy()
    quad = torch.from_numpy(aux.quad[idx])
    target = aux.target[torch.from_numpy(idx)]

    def loss_on() -> torch.Tensor:
        lat = enc.encoder(aux.embeddings[quad.reshape(-1)]).view(len(idx), 4, -1)
        pred = (midpoint.midpoint_deviation(lat) - aux.mu_e) / aux.sd_e
        return midpoint.normalized_huber(pred, target)

    params = [p for p in enc.encoder.parameters() if p.requires_grad]
    before = float(loss_on())
    grads = torch.autograd.grad(loss_on(), params)
    for p, g in zip(params, grads):
        p.grad = g.clone()
    torch.optim.SGD(params, lr=1e-3).step()
    after = float(loss_on())
    assert after < before
