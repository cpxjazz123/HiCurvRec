"""Issue #669: the QINCo residual MLPs have no linear bias.

Author QINCoStep (Qinco v1, f6ebc7cc):
    residual_block = Sequential(Linear(d, h, bias=False), ReLU,
                                Linear(h, d, bias=False))
    h = c + MLPconcat([c, xhat]); for block: h = h + block(h)
Only the concatenation projection MLPconcat keeps its bias.  The candidate
previously used the default bias in both residual linears.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.qinco import QincoLayer, ResidualBlock  # noqa: E402
import train_rqvae as entry  # noqa: E402

TOLERANCE = 1e-6


def _author_vectors(cond: QincoLayer, previous: torch.Tensor) -> torch.Tensor:
    """Base-first step with the author's bias-free residual MLPs."""
    dim = cond.dim
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    weight = torch.cat([cond.proj.weight[:, dim:], cond.proj.weight[:, :dim]], dim=1)
    cc = torch.cat([base, previous.unsqueeze(1).expand_as(base)], dim=-1)
    h = base + F.linear(cc, weight, cond.proj.bias)
    for block in cond.blocks:
        first, second = block.mlp[0], block.mlp[2]
        h = h + F.linear(F.relu(F.linear(h, first.weight, None)), second.weight, None)
    return h


def _author_block(block: ResidualBlock, x: torch.Tensor) -> torch.Tensor:
    first, second = block.mlp[0], block.mlp[2]
    return x + F.linear(F.relu(F.linear(x, first.weight, None)), second.weight, None)


def _model_and_latent(seed: int = 91):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    latent = torch.randn(8, int(model.rq.codebook_dim))
    return model, latent


def _reference_stack(rq, latent: torch.Tensor):
    residual = latent.clone()
    cumulative = torch.zeros_like(latent)
    tokens = []
    with torch.no_grad():
        for level, layer in enumerate(rq.vq_layers):
            if level == 0:
                index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
                quant = F.embedding(index, layer.get_code_embs())
            else:
                vectors = _author_vectors(layer.cond, cumulative)
                if layer.use_sk:
                    distances = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1)
                    centered = layer.center_distance(distances).double()
                    soft = layer.sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
                    index = torch.argmax(soft, dim=-1)
                else:
                    index = torch.cdist(
                        residual.unsqueeze(1), vectors).squeeze(1).argmin(-1)
                quant = vectors[torch.arange(latent.shape[0]), index]
            tokens.append(index)
            residual = residual - quant
            cumulative = cumulative + quant
    return torch.stack(tokens, dim=1), cumulative


def test_residual_block_linears_are_bias_free():
    block = ResidualBlock(8, 16)
    assert block.mlp[0].bias is None
    assert block.mlp[2].bias is None


def test_old_output_bias_witness_deviates_from_the_author():
    torch.manual_seed(0)
    block = ResidualBlock(8, 16)
    x = torch.randn(4, 8)
    first, second = block.mlp[0], block.mlp[2]
    output_bias = torch.randn(8)
    old = x + F.linear(
        F.relu(F.linear(x, first.weight, torch.zeros(16))), second.weight, output_bias)
    author = _author_block(block, x)
    deviation = float((old - author).abs().max())
    assert deviation > TOLERANCE
    assert torch.allclose(block(x), author, atol=TOLERANCE)


def test_projection_keeps_its_bias():
    cond = QincoLayer(16, 8)
    assert cond.proj.bias is not None


def test_conditional_network_values_and_vjp_match_the_author():
    torch.manual_seed(1)
    cond = QincoLayer(16, 8)
    previous = torch.randn(4, 8)

    candidate_input = previous.detach().clone().requires_grad_(True)
    candidate = cond.candidate_vectors(candidate_input)
    index = torch.arange(4) % cond.size
    rows = torch.arange(4)
    candidate_grad = torch.autograd.grad(
        candidate[rows, index].sum(), candidate_input)[0]

    reference_input = previous.detach().clone().requires_grad_(True)
    reference = _author_vectors(cond, reference_input)
    reference_grad = torch.autograd.grad(
        reference[rows, index].sum(), reference_input)[0]

    value_error = float((candidate - reference).abs().max())
    gradient_error = float((candidate_grad - reference_grad).abs().max())
    assert value_error <= TOLERANCE, f"value error {value_error:.3e}"
    assert gradient_error <= TOLERANCE, f"gradient error {gradient_error:.3e}"


def test_full_stack_regressions():
    model, latent = _model_and_latent()
    output, parts, _, tokens = model.rq(latent)
    reference_tokens, reference_cumulative = _reference_stack(model.rq, latent)
    assert torch.equal(tokens, reference_tokens)
    limit = TOLERANCE * max(1.0, float(reference_cumulative.abs().max()))
    error = float((output - reference_cumulative).abs().max())
    assert error <= limit, f"cumulative error {error:.3e}"

    with torch.no_grad():
        first_layer = torch.cdist(latent, model.rq.vq_layers[0].get_code_embs()).argmin(-1)
    assert torch.equal(tokens[:, 0], first_layer)

    path = Path("results/research/issue669_qinco_reload.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.rq.state_dict(), path)
    other, _ = _model_and_latent(seed=92)
    other.rq.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other.rq(latent)[3], tokens)
    path.unlink()

    model2, latent2 = _model_and_latent(seed=93)
    output2, parts2, _, _ = model2.rq(latent2)
    prefix = sum(F.mse_loss(item, model2.rq.qinco_latent)
                 for item in model2.rq.qinco_prefixes)
    prefix.backward()
    assert all(
        layer.cond.proj.weight.grad is not None
        and float(layer.cond.proj.weight.grad.abs().sum()) > 0
        for layer in model2.rq.vq_layers[1:])
