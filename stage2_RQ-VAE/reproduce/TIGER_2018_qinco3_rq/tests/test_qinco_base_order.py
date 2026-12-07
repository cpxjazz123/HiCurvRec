"""Issue #668: the base codeword enters the residual blocks first.

Author QINCoStep.decode/encode (Qinco v1, f6ebc7cc):
    h = c + MLPconcat([c, xhat])
    for block in blocks: h = h + MLP(block)(h)
    return h
The candidate previously ran the blocks on the affine output and added the
base codeword last, i.e. c + F(P) instead of F(c + P).  These tests compare the
real candidate path with an independent author-order implementation that maps
the candidate's (xhat, c) projection weights to the author's (c, xhat) order.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.qinco import QincoLayer  # noqa: E402
import train_rqvae as entry  # noqa: E402

TOLERANCE = 1e-6


def _author_candidate_vectors(cond: QincoLayer, previous: torch.Tensor) -> torch.Tensor:
    """The author's step output with the projection weights reordered.

    The candidate projects [previous_reconstruction, base]; the author projects
    [base, previous_reconstruction], so the first D columns of the candidate
    weight belong to previous and the last D to the base.
    """
    dim = cond.dim
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    weight = torch.cat([cond.proj.weight[:, dim:], cond.proj.weight[:, :dim]], dim=1)
    cc = torch.cat([base, previous.unsqueeze(1).expand_as(base)], dim=-1)
    h = base + F.linear(cc, weight, cond.proj.bias)
    for block in cond.blocks:
        h = h + block.mlp(h)
    return h


def _old_candidate_vectors(cond: QincoLayer, previous: torch.Tensor) -> torch.Tensor:
    """The removed order: blocks on the affine output, base added last."""
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    pairs = torch.cat([previous.unsqueeze(1).expand_as(base), base], dim=-1)
    h = cond.proj(pairs.reshape(-1, 2 * cond.dim)).view(*base.shape)
    for block in cond.blocks:
        h = block(h)
    return base + h


def _model_and_latent(seed: int = 71):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    latent = torch.randn(8, int(model.rq.codebook_dim))
    return model, latent


def _reference_stack(rq, latent: torch.Tensor):
    """Selection + cumulative reconstruction with the author candidate order."""
    residual = latent.clone()
    cumulative = torch.zeros_like(latent)
    tokens = []
    with torch.no_grad():
        for level, layer in enumerate(rq.vq_layers):
            if level == 0:
                index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
                quant = F.embedding(index, layer.get_code_embs())
            else:
                vectors = _author_candidate_vectors(layer.cond, cumulative)
                if layer.use_sk:
                    distances = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1)
                    centered = layer.center_distance(distances).double()
                    soft = layer.sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
                    index = torch.argmax(soft, dim=-1)
                else:
                    distances = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1)
                    index = torch.argmin(distances, dim=-1)
                quant = vectors[torch.arange(latent.shape[0]), index]
            tokens.append(index)
            residual = residual - quant
            cumulative = cumulative + quant
    return torch.stack(tokens, dim=1), cumulative


def test_conditional_candidates_match_the_author_order():
    torch.manual_seed(0)
    cond = QincoLayer(16, 8)
    previous = torch.randn(4, 8)
    reference = _author_candidate_vectors(cond, previous)
    old = _old_candidate_vectors(cond, previous)
    deviation = float((old - reference).abs().max())
    assert deviation > TOLERANCE, "the old base-last order must be visible"
    candidate = cond.candidate_vectors(previous)
    error = float((candidate - reference).abs().max())
    assert error <= TOLERANCE, f"candidate error {error:.3e}"


def test_real_stack_selection_and_reconstruction_match_the_author_order():
    model, latent = _model_and_latent()
    rq = model.rq
    output, _, _, tokens = rq(latent)
    reference_tokens, reference_cumulative = _reference_stack(rq, latent)
    assert torch.equal(tokens, reference_tokens)
    # Three cumulative float32 additions: apply the 1e-6 operator tolerance
    # relative to the cumulative magnitude (the evidence also checks float64).
    limit = TOLERANCE * max(1.0, float(reference_cumulative.abs().max()))
    error = float((output - reference_cumulative).abs().max())
    assert error <= limit, f"cumulative error {error:.3e} > {limit:.3e}"


def test_selected_candidate_gradient_matches_the_author_order():
    model, _ = _model_and_latent(seed=73)
    cond = model.rq.vq_layers[1].cond
    previous = torch.randn(4, int(model.rq.codebook_dim))
    index = torch.arange(previous.shape[0]) % cond.size
    rows = torch.arange(previous.shape[0])

    candidate_input = previous.detach().clone().requires_grad_(True)
    candidate = cond.candidate_vectors(candidate_input)
    candidate_grad = torch.autograd.grad(
        candidate[rows, index].sum(), candidate_input)[0]

    reference_input = previous.detach().clone().requires_grad_(True)
    reference = _author_candidate_vectors(cond, reference_input)
    reference_grad = torch.autograd.grad(
        reference[rows, index].sum(), reference_input)[0]
    error = float((candidate_grad - reference_grad).abs().max())
    assert error <= TOLERANCE, f"gradient error {error:.3e}"


def test_first_layer_and_checkpoint_reload_still_hold():
    model, latent = _model_and_latent(seed=79)
    with torch.no_grad():
        expected = torch.cdist(latent, model.rq.vq_layers[0].get_code_embs()).argmin(-1)
        tokens = model.rq(latent)[3]
    assert torch.equal(tokens[:, 0], expected)
    path = Path("results/research/issue668_qinco_reload.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.rq.state_dict(), path)
    other, _ = _model_and_latent(seed=80)
    other.rq.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other.rq(latent)[3], tokens)
    path.unlink()
