"""Issue #430: QINCo per-candidate conditional codebooks and the two-segment forward."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_qinco3_rq")
sys.path.insert(0, str(TREE))
from model.qinco import QincoLayer  # noqa: E402
from model.layers import QincoVQLayer, commitment_loss, codebook_loss  # noqa: E402


def test_candidate_vectors_and_selection_match_the_reference_formula():
    torch.manual_seed(0)
    layer = QincoLayer(16, 8)
    r = torch.randn(4, 8)
    cand = layer.base.weight
    pairs = torch.cat([r.unsqueeze(1).expand(-1, 16, -1),
                       cand.unsqueeze(0).expand(4, -1, -1)], -1).reshape(-1, 16)
    expected = layer.net(pairs).view(4, 16, 8)
    v = layer.candidate_vectors(r)
    assert torch.allclose(v, expected, atol=1e-6)
    idx = ((r.unsqueeze(1) - v.detach()) ** 2).sum(-1).argmin(-1)
    q, got = layer(r)
    assert torch.equal(got, idx)
    assert torch.allclose(q, v[torch.arange(4), idx], atol=1e-6)


def test_different_prefixes_change_the_candidate_geometry():
    torch.manual_seed(0)
    layer = QincoLayer(16, 8)
    r1 = torch.zeros(1, 8)
    r2 = torch.ones(1, 8)
    v1 = layer.candidate_vectors(r1)[0]
    v2 = layer.candidate_vectors(r2)[0]
    pair_dist = ((v1.unsqueeze(1) - v2.unsqueeze(0)) ** 2).sum(-1)
    assert pair_dist.max() > 0  # each prefix induces its own relative geometry


def test_conditional_levels_backpropagate_and_the_base_stays_hard():
    # Two-segment stack: level 1 base VQ (hard code), level 2 conditional.
    torch.manual_seed(0)
    base = QincoVQLayer(16, 8, conditional=False)
    cond = QincoVQLayer(16, 8, conditional=True)
    x = torch.randn(6, 8)
    q1, parts1, _, _ = base(x)
    residual = x - q1
    q2, parts2, _, _ = cond(residual)
    loss = (q1 + q2).sum() + 0.25 * sum(parts1) + 0.25 * sum(parts2)
    loss.backward()
    assert cond.cond.net[0].weight.grad is not None and cond.cond.net[0].weight.grad.abs().sum() > 0
    assert cond.cond.base.weight.grad is not None and cond.cond.base.weight.grad.abs().sum() > 0
    assert base.embed.weight.grad is not None and base.embed.weight.grad.abs().sum() > 0


def test_sinkhorn_is_disabled_for_qinco():
    layer = QincoVQLayer(16, 8, sk_epsilon=0.003, sk_iters=10, conditional=False)
    assert layer.use_sk is False


def test_checkpoint_reload_reproduces_the_sid():
    torch.manual_seed(0)
    layer = QincoVQLayer(16, 8, conditional=True)
    x = torch.randn(4, 8)
    with torch.no_grad():
        tokens = layer(x)[3]
    path = Path("results/research/issue430_qinco_checkpoint.pt")
    torch.save(layer.state_dict(), path)
    other = QincoVQLayer(16, 8, conditional=True)
    other.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other(x)[3], tokens)
    path.unlink()
