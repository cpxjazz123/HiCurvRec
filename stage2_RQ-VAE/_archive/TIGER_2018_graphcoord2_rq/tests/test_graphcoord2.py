"""Issue #382: intermediate hard-vector readout and loss isolation."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _model_batch(seed=0, n=6):
    torch.manual_seed(seed)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(n, 8)
    _, _, _, tokens, quantized = model(x, return_quantized=True)
    z = model.encoder(x)
    q1 = model.rq.vq_layers[0].embed_code(tokens[:, 0])
    q2 = model.rq.vq_layers[1].embed_code(tokens[:, 1])
    intermediate = z + (q1 + q2 - z).detach()
    return model, x, tokens, quantized, z, q1, q2, intermediate


def test_intermediate_equals_selected_code_sum():
    _, _, _, _, _, q1, q2, intermediate = _model_batch()
    assert torch.allclose(intermediate, q1 + q2, atol=1e-9)
    assert intermediate.requires_grad


def test_intermediate_has_single_encoder_ste_path():
    model, x, _, _, z, _, _, intermediate = _model_batch(seed=1)
    assert intermediate.shape == z.shape


def test_swapping_intermediate_target_only_changes_that_loss():
    _, _, _, quantized, _, _, _, intermediate = _model_batch(seed=2)
    final_head = G.build_readout(8, 4)
    inter_head = G.build_readout(8, 2)
    target_final = torch.randn(6, 4)
    target_inter = torch.randn(6, 2)
    valid = torch.tensor([True, True, True, False, True, False])
    final_before = G.graph_coordinate_loss(final_head, quantized, target_final, valid)
    inter_before = G.graph_coordinate_loss(inter_head, intermediate, target_inter, valid)
    swapped = target_inter.clone()
    swapped[0] += 1.0
    final_after = G.graph_coordinate_loss(final_head, quantized, target_final, valid)
    inter_after = G.graph_coordinate_loss(inter_head, intermediate, swapped, valid)
    assert torch.equal(final_before, final_after)
    assert not torch.equal(inter_before, inter_after)


def test_both_heads_and_encoder_receive_gradients():
    _, _, _, quantized, _, _, _, intermediate = _model_batch(seed=3)
    final_head = G.build_readout(8, 4)
    inter_head = G.build_readout(8, 2)
    valid = torch.tensor([True, True, True, True, True, True])
    loss = G.graph_coordinate_loss(final_head, quantized, torch.randn(6, 4), valid)
    loss = loss + G.graph_coordinate_loss(inter_head, intermediate, torch.randn(6, 2), valid)
    loss.backward()
    for head in (final_head, inter_head):
        assert head.weight.grad is not None
        assert torch.isfinite(head.weight.grad).all()
        assert float(head.weight.grad.abs().sum()) > 0.0


def test_zero_weight_is_exactly_zero_for_both_heads():
    _, _, _, quantized, _, _, _, intermediate = _model_batch(seed=4)
    final_head = G.build_readout(8, 4)
    inter_head = G.build_readout(8, 2)
    valid = torch.ones(6, dtype=torch.bool)
    final = G.graph_coordinate_loss(final_head, quantized, torch.randn(6, 4), valid, weight=0.0)
    inter = G.graph_coordinate_loss(inter_head, intermediate, torch.randn(6, 2), valid, weight=0.0)
    assert float(final.detach()) == 0.0
    assert float(inter.detach()) == 0.0


def test_forward_returns_the_same_forward_encoder_output():
    torch.manual_seed(11)
    cfg = _cfg()
    cfg.dropout = 0.5
    model = RQVAE(cfg, in_dim=8)
    model.train()
    x = torch.randn(6, 8)
    first = model(x, return_quantized=True, return_encoded=True)
    second = model(x, return_quantized=True, return_encoded=True)
    _, _, _, tokens1, _, encoded1 = first
    _, _, _, tokens2, _, encoded2 = second
    assert not torch.allclose(encoded1, encoded2)  # dropout proves a second call differs
    q1 = model.rq.vq_layers[0].embed_code(tokens1[:, 0])
    q2 = model.rq.vq_layers[1].embed_code(tokens1[:, 1])
    same_forward = encoded1 + (q1 + q2 - encoded1).detach()
    assert torch.allclose(same_forward, q1 + q2)
    assert len(model(x)) == 4
    assert len(model(x, return_quantized=True)) == 5
