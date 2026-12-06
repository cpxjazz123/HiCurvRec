"""Issue #720: R3 SC/PD clusters use the full three-code SID.

Two items with the same first code but different later codes must not be
merged.  The cluster key is the three-column hard token tuple from Eq. (7),
before collision extension.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import r3  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=2,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _independent_groups(cluster):
    if cluster.dim() == 1:
        return [(cluster == value) for value in torch.unique(cluster).tolist()]
    return [((cluster == value).all(dim=1)) for value in torch.unique(cluster, dim=0)]


def _reference_sc(q, cluster):
    total = q.new_zeros(())
    used = 0
    for members in _independent_groups(cluster):
        count = int(members.sum())
        if count < 2:
            continue
        block = F.normalize(q[members], dim=-1)
        sim = block @ block.t()
        total = total + (sim.sum() - sim.diag().sum()) / (count * count - count)
        used += 1
    return total / used if used else q.new_zeros(())


def _reference_pd(p, cluster):
    centroids = []
    for members in _independent_groups(cluster):
        if int(members.sum()) == 0:
            continue
        centroids.append(F.normalize(p[members].mean(0), dim=-1))
    if len(centroids) < 2:
        return p.new_zeros(())
    c = torch.stack(centroids)
    sim = c @ c.t()
    iu = torch.triu_indices(len(centroids), len(centroids), offset=1)
    values = torch.exp(-2.0 * (1.0 - sim[iu[0], iu[1]]))
    return torch.log(values.mean().clamp_min(1e-12))


def _example():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                     dtype=torch.float64)
    p = q.clone()
    sids = torch.tensor([[3, 1, 0], [3, 1, 0], [3, 2, 0], [3, 2, 0]])
    return q, p, sids


def test_full_sid_groups_first_code_does_not_merge():
    q, p, sids = _example()
    full_sc = r3.semantic_cohesion(q, sids)
    full_pd = r3.preference_discrimination(p, sids)
    old_sc = r3.semantic_cohesion(q, sids[:, 0])
    old_pd = r3.preference_discrimination(p, sids[:, 0])
    assert abs(float(full_sc) - 1.0) <= 1e-12
    assert abs(float(full_pd) + 2.0) <= 1e-12
    assert abs(float(old_sc) - 1 / 3) <= 1e-12
    assert abs(float(old_pd)) <= 1e-12
    loss = r3.metric_losses(q, p, sids)
    ref = -_reference_sc(q, sids) + _reference_pd(p, sids)
    assert abs(float(loss) - float(ref)) <= 1e-12


def test_third_code_separates_clusters():
    q, p, sids = _example()
    sids = torch.tensor([[3, 1, 0], [3, 1, 0], [3, 1, 1], [3, 1, 1]])
    assert abs(float(r3.semantic_cohesion(q, sids)) - 1.0) <= 1e-12
    assert abs(float(r3.preference_discrimination(p, sids)) + 2.0) <= 1e-12
    ref = -_reference_sc(q, sids) + _reference_pd(p, sids)
    assert abs(float(r3.metric_losses(q, p, sids)) - float(ref)) <= 1e-12


def test_gradients_match_independent_full_sid_groups():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                     dtype=torch.float64, requires_grad=True)
    p = q.detach().clone().requires_grad_(True)
    sids = torch.tensor([[3, 1, 0], [3, 1, 0], [3, 2, 0], [3, 2, 0]])
    loss = r3.metric_losses(q, p, sids)
    loss.backward()
    ref_q = q.detach().clone().requires_grad_(True)
    ref_p = p.detach().clone().requires_grad_(True)
    ref = -_reference_sc(ref_q, sids) + _reference_pd(ref_p, sids)
    ref.backward()
    assert abs(float(loss) - float(ref)) <= 1e-12
    assert torch.allclose(q.grad, ref_q.grad, atol=1e-12)
    assert torch.allclose(p.grad, ref_p.grad, atol=1e-12)


def test_real_forward_uses_full_tokens_for_metric():
    torch.manual_seed(6)
    model = RQVAE(_cfg(), in_dim=2)
    x = torch.randn(12, 2)
    encoded = model.encoder(x)
    quantized, _, _, tokens = model.rq(encoded)
    reconstructed, metric, _, forward_tokens = model(x)
    assert torch.equal(forward_tokens, tokens)
    expected = r3.LAMBDA_METRIC * (
        -_reference_sc(quantized, tokens) + _reference_pd(x, tokens))
    assert abs(float(metric) - float(expected)) <= 1e-7
    assert reconstructed.shape == x.shape
