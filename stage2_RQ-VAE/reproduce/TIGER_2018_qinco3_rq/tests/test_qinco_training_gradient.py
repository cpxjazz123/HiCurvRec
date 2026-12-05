"""Issue #671: QINCo codebooks/conditional nets train on the prefix objective.

The author selects hard codes without gradients, reconstructs every prefix
differentiably and optimises the sum of prefix MSEs.  The trainer also feeds
the per-level local ``codebook_loss(residual, q)`` into the same backward, so
the QINCo parameters receive an extra local codebook gradient.  This module
compares the full trainer loss with the prefix-only reference per parameter.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.layers import RQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402
from losses import build_loss  # noqa: E402
import train_rqvae as entry  # noqa: E402

TOLERANCE = 1e-6


def _small_config():
    return SimpleNamespace(
        codebook_num=3, codebook_dim=8, codebook_size=16, vq_type="qinco",
        beta=0.25, sk_epsilon=-1.0, sk_iters=-1, fix_code_embs=False,
        ema_decay=0.99)


def _qinco_params(rq: RQLayer):
    params = {"l0.embed": rq.vq_layers[0].embed.weight}
    for level, layer in enumerate(rq.vq_layers[1:], 1):
        params[f"l{level}.base"] = layer.cond.base.weight
        params[f"l{level}.proj"] = layer.cond.proj.weight
        params[f"l{level}.proj_bias"] = layer.cond.proj.bias
        for index, block in enumerate(layer.cond.blocks):
            params[f"l{level}.b{index}.w1"] = block.mlp[0].weight
            params[f"l{level}.b{index}.w2"] = block.mlp[2].weight
    return params


def _losses(rq: RQLayer, config, x: torch.Tensor):
    reconstructed, parts, _, tokens = rq(x)
    criterion = build_loss(config)
    total, components = criterion(reconstructed, x, parts)
    latent = rq.qinco_latent
    prefix = sum(F.mse_loss(item, latent) for item in rq.qinco_prefixes)
    commitment = float(config.beta) * sum(commit for commit, _ in parts) / len(parts)
    return total + prefix, prefix, components, commitment, reconstructed, tokens


def _grads(loss, params):
    grads = torch.autograd.grad(
        loss, list(params.values()), retain_graph=True, allow_unused=True)
    result = {}
    for (name, param), grad in zip(params.items(), grads):
        result[name] = torch.zeros_like(param) if grad is None else grad
    return result


def test_full_training_gradient_matches_the_prefix_reference():
    torch.manual_seed(0)
    rq = RQLayer(_small_config())
    x = torch.randn(32, 8)
    full, prefix, components, _, _, _ = _losses(rq, _small_config(), x)
    params = _qinco_params(rq)
    full_grads = _grads(full, params)
    prefix_grads = _grads(prefix, params)
    mismatched = [name for name in params
                  if not torch.allclose(full_grads[name], prefix_grads[name], atol=TOLERANCE)]
    assert not mismatched, f"extra gradient on {mismatched}"


def test_local_codebook_term_has_no_qinco_parameter_gradient():
    torch.manual_seed(1)
    rq = RQLayer(_small_config())
    x = torch.randn(32, 8).requires_grad_(True)
    _, _, components, _, _, _ = _losses(rq, _small_config(), x)
    quantization = components["quantization"]
    parts = rq(x)[1]
    assert not parts[-1][1].requires_grad
    params = _qinco_params(rq)
    grads = _grads(quantization, params)
    nonzero = [name for name, grad in grads.items() if float(grad.abs().max()) > 0]
    assert not nonzero, f"local codebook term still moves {nonzero}"


def test_encoder_and_decoder_keep_framework_gradients():
    torch.manual_seed(2)
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=768)
    embeddings = torch.randn(8, 768)
    reconstructed, parts, _, _ = model(embeddings)
    criterion = build_loss(config)
    total, components = criterion(reconstructed, embeddings, parts)
    prefix = sum(F.mse_loss(item, model.rq.qinco_latent)
                 for item in model.rq.qinco_prefixes)
    full = total + prefix
    commitment = float(config.beta) * sum(commit for commit, _ in parts) / len(parts)
    framework = components["reconstruction"] + commitment + prefix
    params = {"encoder": list(model.encoder.parameters()),
              "decoder": list(model.decoder.parameters())}
    flat = {f"{group}.{index}": param
            for group, values in params.items()
            for index, param in enumerate(values)}
    full_grads = _grads(full, flat)
    framework_grads = _grads(framework, flat)
    for name in flat:
        assert torch.allclose(full_grads[name], framework_grads[name], atol=TOLERANCE), name


def test_real_config_full_gradient_matches_the_prefix_reference():
    torch.manual_seed(3)
    config = entry._tokenizer_config()
    rq = RQLayer(config)
    x = torch.randn(8, int(config.codebook_dim))
    full, prefix, _, _, _, _ = _losses(rq, config, x)
    params = _qinco_params(rq)
    full_grads = _grads(full, params)
    prefix_grads = _grads(prefix, params)
    mismatched = [name for name in params
                  if not torch.allclose(full_grads[name], prefix_grads[name], atol=TOLERANCE)]
    assert not mismatched, f"real config extra gradient on {mismatched}"
