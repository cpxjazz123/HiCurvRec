"""Issue #597: volume-preserving conformal parallel transport tests."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import conformal_pt as CPT
from model import RQVAE

def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)

def test_zero_curvature_is_exactly_euclidean():
    lam = CPT.block_lambda(torch.randn(16, 32), torch.zeros(4))
    assert torch.equal(lam, torch.ones_like(lam))
    model = RQVAE(_cfg(), in_dim=32)
    model.rq.set_curvatures([0.0, 0.0, 0.0, 0.0])
    x = torch.randn(6, 32)
    rec, quant, _, tokens, quantized = model(x, return_quantized=True)
    manual = sum(model.rq.vq_layers[i].embed_code(tokens[:, i]) for i in range(3))
    assert torch.allclose(quantized, manual, atol=1e-6)
    assert torch.allclose(rec, model.decoder(manual), atol=1e-6)

def test_volume_conservation_and_monotonicity():
    torch.manual_seed(3)
    prefix = torch.randn(64, 32)
    raw = CPT.init_raw_curvature([-0.6, 0.5, 0.0, 0.7])
    lam = CPT.block_lambda(prefix, raw)
    running = torch.sqrt(lam.square().mean(0) + 1e-12)
    hat = CPT.normalized_lambda(lam, running, training=False)
    assert torch.allclose(hat.square().mean(0), torch.ones(4), atol=1e-6)
    radius = torch.linspace(0.0, 4.0, 64)
    q = torch.zeros(64, 32)
    for block in range(4):
        q[:, block*8:(block+1)*8] = radius[:, None]
    lams = CPT.block_lambda(q, raw)
    assert torch.all(lams[1:, 0] >= lams[:-1, 0] - 1e-7)
    assert torch.all(lams[1:, 1] <= lams[:-1, 1] + 1e-7)
    assert torch.equal(lams[:, 2], torch.ones(64))

def test_full_chain_gradients_are_finite_and_nonzero():
    torch.manual_seed(5)
    model = RQVAE(_cfg(), in_dim=32)
    model.rq.set_curvatures([-0.6, 0.5, 0.0, 0.7])
    x = torch.randn(8, 32)
    target = torch.randn(8, 32)
    rec, quant, _, tokens, quantized = model(x, return_quantized=True)
    head = torch.nn.Linear(32, 32)
    loss = rec.square().mean() + quant + quantized.square().mean() + head(quantized).sub(target).square().mean()
    loss.backward()
    assert model.rq.raw_c.grad is not None and torch.isfinite(model.rq.raw_c.grad).all()
    assert float(model.rq.raw_c.grad.abs().sum()) > 0.0
    for level in range(3):
        grad = model.rq.vq_layers[level].embed.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0
    for parameter in list(model.encoder.parameters()) + list(model.decoder.parameters()):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert float(sum(p.grad.abs().sum() for p in model.encoder.parameters())) > 0.0

def test_eval_is_batch_size_independent():
    torch.manual_seed(9)
    model = RQVAE(_cfg(), in_dim=32); model.eval()
    model.rq.set_curvatures([-0.4, 0.3, 0.1, -0.2])
    x = torch.randn(12, 32)
    with torch.no_grad():
        single = [model(x[i:i+1], return_quantized=True) for i in range(12)]
        whole = model(x, return_quantized=True)
    for i, out in enumerate(single):
        assert torch.equal(out[3], whole[3][i:i+1])
        assert torch.allclose(out[4], whole[4][i:i+1], atol=1e-6)
