"""Issue #718: R3 initialization uses Eq. (5) residuals for later KMeans.

The first KMeans sees the projected residual.  Every later layer must see the
previous residual minus the Top-K original-weight mixture, not the hard argmax
codeword used by the old init path.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sklearn.cluster
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import model.layers as layers  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg(layers=3):
    return SimpleNamespace(hidden_sizes=(4,), codebook_num=layers,
                           codebook_size=tuple([5] * layers), codebook_dim=3,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _codes():
    return torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0],
                         [0.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=torch.float32)


def _reviewed_mix(weights, codes, k=4):
    values, indices = torch.topk(weights, min(k, codes.shape[0]), dim=-1)
    return (values.unsqueeze(-1) * codes[indices]).sum(1)


def _reviewed_residual(residual, centers):
    scores = F.normalize(residual, dim=-1) @ F.normalize(centers, dim=-1).t()
    weights = torch.softmax(scores, dim=-1)
    return residual - _reviewed_mix(weights, centers)


class _Spy:
    records = []

    def __init__(self, *args, **kwargs):
        self.inner = _Spy.original(*args, **kwargs)
        self.records.append(self)

    def fit(self, values):
        _Spy.records.append(np.array(values, copy=True))
        return self.inner.fit(values)

    @property
    def cluster_centers_(self):
        return self.inner.cluster_centers_


def _run_init(model, x):
    original = layers.KMeans
    _Spy.original = original
    _Spy.records = []
    sklearn.cluster.KMeans = _Spy
    try:
        model.init_codebook(x)
    finally:
        sklearn.cluster.KMeans = original
    return [record for record in _Spy.records if isinstance(record, np.ndarray)]


def test_first_layer_input_is_projection_and_later_use_topk_residual():
    model = RQVAE(_cfg(3), in_dim=3).eval()
    model.encoder = torch.nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 0.0, 1.0]))
    x = _codes()
    inputs = _run_init(model, x)
    assert len(inputs) == 3
    assert np.allclose(inputs[0], x.numpy(), atol=0)

    residual = x
    for level in range(2):
        centers = model.rq.vq_layers[level].get_code_embs().detach()
        reviewed = _reviewed_residual(residual, centers)
        assert np.allclose(inputs[level + 1], reviewed.numpy(), atol=1e-6)
        # The old hard argmax residual would have been (0,0,0) for these points.
        hard = residual - centers[torch.argmax(
            F.normalize(residual, dim=-1) @ F.normalize(centers, dim=-1).t(), dim=-1)]
        assert not np.allclose(inputs[level + 1], hard.numpy(), atol=1e-6)
        residual = reviewed


def test_fixed_counterexample_second_layer_input():
    """The five-code counterexample at the first fitted layer."""
    model = RQVAE(_cfg(2), in_dim=3).eval()
    model.encoder = torch.nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 0.0, 1.0]))
    # The five inputs are also the five first-layer KMeans centers.
    inputs = _run_init(model, _codes())
    first_centers = model.rq.vq_layers[0].get_code_embs().detach()
    codes = _codes()
    weights = torch.softmax(
        F.normalize(codes, dim=-1) @ F.normalize(first_centers, dim=-1).t(), dim=-1)
    expected = codes - _reviewed_mix(weights, first_centers)
    assert torch.allclose(torch.sort(first_centers, dim=0).values,
                          torch.sort(codes, dim=0).values, atol=1e-6)
    assert np.allclose(inputs[1], expected.numpy(), atol=1e-6)
    # Old path subtracted the selected centroid, giving exactly zero.
    old = codes - first_centers[weights.argmax(-1)]
    assert torch.equal(old, torch.zeros_like(old))


def test_full_forward_and_reload_regression():
    torch.manual_seed(4)
    model = RQVAE(_cfg(3), in_dim=3).eval()
    model.encoder = torch.nn.Identity()
    z = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    clone = RQVAE(_cfg(3), in_dim=3).eval()
    clone.encoder = torch.nn.Identity()
    clone.load_state_dict(model.state_dict())
    assert torch.equal(clone.get_indices(z), model.get_indices(z))
    assert torch.isfinite(cumulative).all()
