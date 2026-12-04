"""Issue #219 CGV items 1-3: the P4 metric, the ST prefix and the gradient path.

Every assertion targets a value a wrong implementation would change: the
achievable-gain ceiling, the hard-forward identity of the ST proxy, and the fact
that P4-only backward reaches the encoder and the selected codebook entries.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from p4_topoq import (MARGIN, MAX_GAIN, P4_MAX_GAIN_CEILING, level_softmax,  # noqa: E402
                      p4_gain, p4_loss, prefix_agreement, ste, z_p4_gain)


def test_ceiling_and_margin_are_the_derived_constants():
    assert abs(MAX_GAIN - 2.0 / 3.0) < 1e-12
    assert abs(MARGIN - 1.0 / 3.0) < 1e-12
    assert abs(P4_MAX_GAIN_CEILING - 2.0 / 3.0) < 1e-12


def test_p4_gain_known_values():
    nodes = np.array([[0, 1, 2, 3]])
    assert p4_gain(np.array([[5], [5], [5], [5]]), nodes, 1)["gain"] == 0.0
    split = np.array([[1], [1], [2], [2]])
    result = p4_gain(split, nodes, 1)
    assert abs(result["gain"] - 2.0 / 3.0) < 1e-12, result
    assert abs(result["edge_share"] - 2.0 / 3.0) < 1e-12
    assert result["nonedge_share"] == 0.0
    three_one = np.array([[1], [1], [1], [2]])
    assert abs(p4_gain(three_one, nodes, 1)["gain"] - 1.0 / 3.0) < 1e-12
    assert p4_gain(np.array([[1], [2], [3], [4]]), nodes, 1)["gain"] == 0.0


def test_p4_gain_prefix_depths():
    """A deeper prefix can only lose agreement: the L2 gain is never above L1."""
    nodes = np.array([[0, 1, 2, 3]])
    split = np.array([[1, 9], [1, 9], [2, 3], [2, 3]])
    assert abs(p4_gain(split, nodes, 1)["gain"] - 2.0 / 3.0) < 1e-12
    assert abs(p4_gain(split, nodes, 2)["gain"] - 2.0 / 3.0) < 1e-12
    broken = np.array([[1, 9], [1, 8], [2, 3], [2, 3]])
    assert abs(p4_gain(broken, nodes, 1)["gain"] - 2.0 / 3.0) < 1e-12
    assert abs(p4_gain(broken, nodes, 2)["gain"] - 1.0 / 3.0) < 1e-12


def test_p4_gain_follows_the_path_order():
    nodes = np.array([[0, 1, 2, 3]])
    codes = np.array([[1], [1], [2], [2]])
    reversed_nodes = nodes[:, ::-1].copy()
    assert abs(p4_gain(codes, nodes, 1)["gain"] - 2.0 / 3.0) < 1e-12
    # reversing the path order keeps every edge an edge: the gain is invariant
    assert abs(p4_gain(codes, reversed_nodes, 1)["gain"] - 2.0 / 3.0) < 1e-12


def test_ste_forward_is_hard_and_gradient_is_soft():
    hard = torch.tensor([0.0, 1.0, 0.0])
    soft = torch.tensor([0.2, 0.5, 0.3], requires_grad=True)
    value = ste(hard, soft)
    assert torch.equal(value.detach(), hard)
    value.sum().backward()
    assert torch.allclose(soft.grad, torch.ones_like(soft))


def test_prefix_agreement_matches_the_hard_indicator():
    """One-hot soft distributions reproduce the hard gain exactly."""
    nodes = torch.tensor([[0, 1, 2, 3], [4, 5, 0, 2]])
    hard = torch.tensor([[3, 1, 2], [3, 9, 2], [7, 1, 2], [7, 8, 2],
                         [3, 1, 2], [7, 1, 2], [5, 5, 5], [6, 6, 6]])
    probs = [torch.nn.functional.one_hot(hard[:, level], 12).float() for level in range(3)]
    expected = p4_gain(hard.numpy(), nodes.numpy(), 3)["gain"]
    assert abs(float(prefix_agreement(probs, nodes, 3)) - expected) < 1e-6


def test_z_gain_uses_the_same_edge_minus_nonedge_contrast():
    torch.manual_seed(0)
    nodes = torch.tensor([[0, 1, 2, 3]])
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert abs(float(z_p4_gain(z, nodes)) - 2.0 / 3.0) < 1e-6
    identical = torch.ones(4, 2)
    assert abs(float(z_p4_gain(identical, nodes))) < 1e-6


def test_level_softmax_is_a_distribution_on_the_real_distance():
    from model.layers import VQLayer
    layer = VQLayer(codebook_size=16, codebook_dim=4, beta=0.25)
    latent = torch.randn(7, 4, requires_grad=True)
    probs = level_softmax(layer, latent, temperature=0.5)
    assert probs.shape == (7, 16)
    assert torch.allclose(probs.sum(-1), torch.ones(7), atol=1e-6)
    probs.sum().backward()
    assert latent.grad is not None and torch.isfinite(latent.grad).all()
    assert latent.grad.abs().sum() > 0


def test_p4_loss_is_finite_and_reaches_zero_at_the_ceiling():
    torch.manual_seed(1)
    nodes = torch.tensor([[0, 1, 2, 3]])
    probs = [torch.nn.functional.one_hot(torch.randint(0, 5, (4,)), 6).float()]
    loss = p4_loss(probs, nodes, depth=1)
    assert torch.isfinite(loss) and loss.ndim == 0
    # {A,B},{C,D}: the achievable maximum, so the loss is the hinge's floor value
    perfect = torch.tensor([[0], [0], [1], [1]])
    probs = [torch.nn.functional.one_hot(perfect[:, 0], 2).float()]
    floor = float(torch.nn.functional.softplus(torch.tensor(MARGIN - MAX_GAIN)))
    assert abs(float(p4_loss(probs, nodes, depth=1)) - floor) < 1e-6
    # a partition with no discrimination must cost more than the ceiling split
    sunk = torch.nn.functional.one_hot(torch.zeros(4, dtype=torch.long), 1).float()
    assert float(p4_loss([sunk], nodes, depth=1)) > float(p4_loss(probs, nodes, depth=1))


def test_gradient_reaches_encoder_and_selected_codebook():
    """P4-only backward on the real model: encoder and codebook receive finite grads."""
    from types import SimpleNamespace

    from model import RQVAE

    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=[32, 32, 32],
                             vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=5,
                             hidden_sizes=[16, 16], dropout=0.0,
                             ema_decay=0.99, fix_code_embs=False)
    model = RQVAE(config, in_dim=24)
    items = torch.rand(8, 24)
    model(items)
    nodes = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    probs = [level_softmax(layer, model.rq.last_residuals[level], temperature=0.5)
             for level, layer in enumerate(model.rq.vq_layers)]
    loss = p4_loss(probs, nodes, depth=1)
    loss.backward()
    encoder = list(model.encoder.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder)
    assert any(p.grad.abs().sum() > 0 for p in encoder)
    codes = [layer.get_code_embs() for layer in model.rq.vq_layers]
    assert any(c.grad is not None and c.grad.abs().sum() > 0 for c in codes)


def test_one_step_on_the_aux_term_improves_the_soft_gain():
    """CGV item 3: an optimiser step on P4-only moves the measured gain up.

    The instances are fixed; the loss sees only the P4 term, so any increase is the
    term's own gradient direction rather than the RQ objective's side effect.
    """
    from types import SimpleNamespace

    from model import RQVAE

    torch.manual_seed(3)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=[16, 16, 16],
                             vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=5,
                             hidden_sizes=[16, 16], dropout=0.0,
                             ema_decay=0.99, fix_code_embs=False)
    model = RQVAE(config, in_dim=24)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    items = torch.rand(40, 24)
    nodes = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])

    def gain_now():
        model(items)
        probs = [level_softmax(layer, model.rq.last_residuals[level], temperature=0.5)
                 for level, layer in enumerate(model.rq.vq_layers)]
        return float(prefix_agreement(probs, nodes, 1))

    before = gain_now()
    _, _, _, tokens = model(items)
    probs = [level_softmax(layer, model.rq.last_residuals[level], temperature=0.5)
             for level, layer in enumerate(model.rq.vq_layers)]
    loss = p4_loss(probs, nodes, depth=1)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    after = gain_now()
    assert after > before, (before, after)


def test_gather_items_accepts_a_cuda_index():
    """The regression for the smoke failure: a CUDA index against a host matrix."""
    from p4_topoq import gather_items

    embeddings = torch.arange(40, dtype=torch.float32).view(20, 2)
    index = torch.tensor([3, 7], dtype=torch.long)
    if torch.cuda.is_available():
        index = index.to("cuda")
    picked = gather_items(embeddings, index)
    assert picked.device.type == "cpu"
    assert torch.equal(picked, embeddings[torch.tensor([3, 7])])
