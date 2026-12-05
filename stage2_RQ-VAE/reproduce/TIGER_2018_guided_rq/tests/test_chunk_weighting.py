"""Issue #699: Guided Stage2 chunks are weighted by their item count.

The frozen single-card path accumulates per-item-mean criterion values into one
update.  Dividing each chunk by the number of chunks gives a short tail chunk
1/(b * n_chunks) per item instead of 1/N_total.  These tests compare the real
accumulation helper with an independent single-batch equal-weight reference for
2+1, 1+2 and uniform chunkings, and reproduce the old chunk-sensitive path.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model.model import RQVAE  # noqa: E402

DEVICE = torch.device("cpu")
N_ITEMS = 3


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    basis = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.copy_(basis)
        model.rq.vq_layers[1].embed.weight.copy_(0.35 * basis)
        model.rq.vq_layers[2].embed.weight.copy_(0.20 * basis)
    return model


def _data():
    return torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75]],
        dtype=torch.float32)


def _first_codes():
    return torch.tensor([0, 1, 2], dtype=torch.long)


def _loader(batches):
    return DataLoader(TensorDataset(_data(), _first_codes()),
                      batch_sampler=batches)


def _criterion():
    return train_rqvae.CRITERION


def _grads(model):
    return {name: param.grad.detach().clone()
            for name, param in model.named_parameters() if param.grad is not None}


def _max_grad_error(left, right):
    keys = set(left) & set(right)
    return max((float((left[k] - right[k]).abs().max()) for k in keys),
               default=0.0)


def _reference(base):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    data, first = _data(), _first_codes()
    reconstructed, parts, _, _ = model(data, first_codes=first)
    loss, components = _criterion()(reconstructed, data, parts)
    loss.backward(retain_graph=True)
    grads = _grads(model)
    first_param = model.rq.vq_layers[0].get_code_embs()
    first_grad = torch.autograd.grad(
        components["reconstruction"], first_param, retain_graph=True)[0]
    return {
        "loss": float(loss.detach()),
        "reconstruction": float(components["reconstruction"].detach()),
        "quantization": float(components["quantization"].detach()),
        "grads": grads,
        "first_grad_norm": float(first_grad.norm()),
    }


def _new_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    output = train_rqvae.accumulate_rqvae_chunks(
        model, _loader(batches), _criterion(), DEVICE, N_ITEMS, epoch=1)
    losses, recons, quants, weights, first_total = output
    grads = _grads(model)
    total_weight = sum(weights)
    means = {
        "loss": sum(v * w for v, w in zip(losses, weights)) / total_weight,
        "reconstruction": sum(v * w for v, w in zip(recons, weights)) / total_weight,
        "quantization": sum(v * w for v, w in zip(quants, weights)) / total_weight,
        "first_grad_norm": first_total,
    }
    return model, means, grads


def _old_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    loader = _loader(batches)
    n_chunks = len(loader)
    for batch, first in loader:
        reconstructed, parts, _, _ = model(batch, first_codes=first)
        loss, _ = _criterion()(reconstructed, batch, parts)
        (loss / n_chunks).backward()
    return model, _grads(model)


def _assert_matches_reference(base, batches):
    reference = _reference(base)
    model, means, grads = _new_run(base, batches)
    for key in ("loss", "reconstruction", "quantization"):
        assert math.isclose(means[key], reference[key], abs_tol=1e-6), key
    assert math.isclose(means["first_grad_norm"], reference["first_grad_norm"],
                        abs_tol=1e-6)
    assert _max_grad_error(grads, reference["grads"]) <= 1e-6
    assert set(grads) == set(reference["grads"])

    # Every layer's selected rows match the single-batch reference; unused rows
    # stay zero, including the new direct reconstruction edge.
    for level, layer in enumerate(model.rq.vq_layers):
        got = layer.embed.weight.grad
        wanted = reference["grads"][f"rq.vq_layers.{level}.embed.weight"]
        assert torch.allclose(got, wanted, atol=1e-6)
        # The reference decides which rows are selected by the batch; all other
        # rows must be exactly zero in both.
        reference_selected = wanted.abs().sum(dim=1) > 0
        assert torch.count_nonzero(wanted[~reference_selected]) == 0
        assert torch.count_nonzero(got[~reference_selected]) == 0


def test_2_plus_1_matches_the_single_batch_equal_weight_reference():
    base = _model()
    _assert_matches_reference(base, [[0, 1], [2]])
    reference = _reference(base)
    _, old = _old_run(base, [[0, 1], [2]])
    assert _max_grad_error(old, reference["grads"]) > 1e-6


def test_1_plus_2_matches_the_single_batch_equal_weight_reference():
    base = _model()
    _assert_matches_reference(base, [[0], [1, 2]])
    reference = _reference(base)
    _, old = _old_run(base, [[0], [1, 2]])
    assert _max_grad_error(old, reference["grads"]) > 1e-6


def test_uniform_chunking_is_unchanged_and_matches_the_reference():
    base = _model()
    _assert_matches_reference(base, [[0], [1], [2]])
    reference = _reference(base)
    _, old = _old_run(base, [[0], [1], [2]])
    assert _max_grad_error(old, reference["grads"]) <= 1e-6
