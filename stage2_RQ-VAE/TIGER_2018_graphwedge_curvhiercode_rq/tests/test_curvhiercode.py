"""Issue #595: curvature-adaptive hierarchical codebook alignment tests."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvhiercode as CHC
import graphcoord as G
from model import RQVAE

def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)

def _fixture(seed=0):
    torch.manual_seed(seed)
    model = RQVAE(_cfg(), in_dim=8)
    head = G.build_readout(8, G.RANK)
    x = torch.randn(6, 8)
    target = torch.randn(6, 32)
    valid = torch.ones(6, dtype=torch.bool)
    _, _, _, _, _, vectors = model(x, return_code_vectors=True)
    return model, head, target, valid, vectors

def _grad_norm(tensor):
    return 0.0 if tensor is None else float(tensor.detach().abs().sum())

def _zero_grads(model, head):
    model.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)

def test_three_band_gradients_are_strictly_diagonal():
    for index in range(3):
        model, head, target, valid, vectors = _fixture(seed=index)
        _zero_grads(model, head)
        losses = CHC.separate_band_losses(head, *vectors, target, valid)
        losses[index].backward()
        code_grads = [model.rq.vq_layers[level].embed.weight.grad for level in range(3)]
        assert _grad_norm(code_grads[index]) > 0.0
        for level in range(3):
            if level != index:
                assert _grad_norm(code_grads[level]) == 0.0
        assert _grad_norm(head.weight.grad) == 0.0
        assert sum(_grad_norm(parameter.grad) for parameter in model.encoder.parameters()) == 0.0

def test_flat_curvature_disables_the_codebook_path():
    weights = CHC.prefix_weights([0.0, 0.0, 0.0, 0.0])
    assert weights["kappa"] == 0.0
    model, head, target, valid, vectors = _fixture(seed=5)
    loss = CHC.hierarchical_codebook_loss(head, *vectors, target, valid, weights)
    assert float(loss.detach()) == 0.0

def test_empty_valid_mask_is_finite_zero():
    model, head, target, valid, vectors = _fixture(seed=6)
    loss = CHC.hierarchical_codebook_loss(
        head, *vectors, target, torch.zeros_like(valid), {"kappa": 1.0, "w1": 1/3, "w2": 1/3, "w3": 1/3})
    assert torch.isfinite(loss) and float(loss) == 0.0

def test_default_forward_is_unchanged_and_code_vectors_are_read_only():
    torch.manual_seed(11)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(6, 8)
    base = model(x)
    with_vectors = model(x, return_quantized=True, return_code_vectors=True)
    assert len(base) == 4 and len(with_vectors) == 6
    assert torch.allclose(base[0], with_vectors[0])
    assert torch.allclose(base[1], with_vectors[1])
    assert torch.equal(base[3], with_vectors[3])
