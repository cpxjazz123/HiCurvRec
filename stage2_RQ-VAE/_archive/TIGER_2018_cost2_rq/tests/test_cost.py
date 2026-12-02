"""Issue #432: CoST Eq. 4/5 contrastive reconstruction replacing the MSE."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_cost2_rq")
sys.path.insert(0, str(TREE))
from losses.cost import cost_reconstruction_loss  # noqa: E402
from losses import build_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(hidden_sizes=[512, 256], codebook_dim=32, codebook_num=3,
                           codebook_size=16, vq_type="vq", beta=0.25,
                           sk_epsilon=0.003, sk_iters=10, dropout=0.0)


def test_fixed_tensor_reconciles_eq4():
    torch.manual_seed(0)
    x = torch.randn(5, 8)
    x_hat = torch.randn(5, 8)
    loss = cost_reconstruction_loss(x, x_hat, temperature=0.1)
    a = F.normalize(x, dim=-1)
    b = F.normalize(x_hat, dim=-1)
    logits = (a @ b.t()) / 0.1
    expected = F.cross_entropy(logits, torch.arange(5))
    assert torch.allclose(loss, expected, atol=1e-6)
    # the diagonal is the positive pair: the loss equals -log of the softmax diag.
    manual = -torch.log_softmax(logits, dim=-1)[torch.arange(5), torch.arange(5)].mean()
    assert torch.allclose(loss, manual, atol=1e-6)


def test_gradients_reach_decoder_encoder_and_codebook():
    torch.manual_seed(0)
    config = _config()
    model = RQVAE(config, in_dim=768)
    x = torch.randn(6, 768)
    out, parts, _, _ = model(x)
    criterion = build_loss(SimpleNamespace(beta=0.25, terms=("reconstruction", "quantization")))
    loss, _ = criterion(out, x, parts)
    loss.backward()
    decoder_grads = [p.grad.abs().sum() for p in model.decoder.parameters()
                     if p.grad is not None]
    encoder_grads = [p.grad.abs().sum() for p in model.encoder.parameters()
                     if p.grad is not None]
    assert decoder_grads and float(sum(decoder_grads)) > 0
    assert encoder_grads and float(sum(encoder_grads)) > 0
    assert model.rq.vq_layers[0].embed.weight.grad is not None

def test_checkpoint_reload_reproduces_the_sid():
    torch.manual_seed(0)
    model = RQVAE(_config(), in_dim=768)
    x = torch.randn(4, 768)
    with torch.no_grad():
        tokens = model.get_indices(x)
    path = Path("results/research/issue432_cost_checkpoint.pt")
    torch.save(model.state_dict(), path)
    other = RQVAE(_config(), in_dim=768)
    other.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other.get_indices(x), tokens)
    path.unlink()


def test_default_criterion_keeps_recon_and_adds_the_cost_term():
    from types import SimpleNamespace
    criterion = build_loss(SimpleNamespace(beta=0.25))
    assert criterion.terms == ("reconstruction", "quantization", "cost")
    x = torch.randn(6, 8)
    x_hat = torch.randn(6, 8, requires_grad=True)
    parts = [(torch.tensor(0.5), torch.tensor(0.25))]
    total, components = criterion(x_hat, x, parts)
    from losses import reconstruction_loss
    assert torch.allclose(components["reconstruction"], reconstruction_loss(x_hat, x), atol=1e-6)
    assert torch.allclose(components["cost"],
                          0.1 * cost_reconstruction_loss(x, x_hat), atol=1e-6)
    assert set(components) == {"reconstruction", "quantization", "cost"}
    assert torch.allclose(total, sum(components.values()), atol=1e-6)
