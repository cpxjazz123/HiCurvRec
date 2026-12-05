"""Issue #692: the real Stage2 entry must weight chunks by their item count.

The frozen single-card path accumulates several per-item-mean criterion values
into one update.  Dividing every chunk by the number of chunks gives a short
tail chunk 1/(b * n_chunks) per item instead of 1/N_total; the fixed entry
multiplies each chunk mean by b / N_total.  These tests compare the actual
accumulation helper with a single-batch equal-weight reference for 2+1, 1+2
and uniform chunkings, and reproduce the old chunk-sensitive path.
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


def _criterion():
    return train_rqvae.CRITERION


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=2, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[1].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight[0].zero_()
        model.rq.vq_layers[2].embed.weight[1].copy_(torch.tensor([0.6, 0.8]))
    return model


def _data():
    # Three different reconstruction targets, in the fixed order used by every
    # chunking; the model and codebooks are identical across runs.
    torch.manual_seed(1)
    return torch.tensor([[1.0] * 8, [0.1] * 8, [2.0] * 8])


def _loader(batches):
    dataset = TensorDataset(_data())
    return DataLoader(dataset, batch_sampler=batches)


def _grads(model):
    return {name: param.grad.detach().clone()
            for name, param in model.named_parameters() if param.grad is not None}


def _new_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    losses, recons = train_rqvae.accumulate_rqvae_chunks(
        model, _loader(batches), _criterion(), DEVICE, N_ITEMS, epoch=1)
    return model, losses, recons, _grads(model)


def _old_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    loader = _loader(batches)
    n_chunks = len(loader)
    for (batch,) in loader:
        reconstructed, quant_parts, _, _ = model(batch)
        loss, _ = _criterion()(reconstructed, batch, quant_parts)
        (loss / n_chunks).backward()
    return model, _grads(model)


def _max_grad_error(left, right):
    keys = set(left) | set(right)
    return max((float((left[k] - right[k]).abs().max())
                for k in keys if k in left and k in right), default=0.0)


def test_2_plus_1_matches_the_single_batch_equal_weight_reference():
    base = _model()
    ref_model, _, _, ref = _new_run(base, [[0, 1, 2]])
    new_model, _, _, new = _new_run(base, [[0, 1], [2]])
    old_model, old = _old_run(base, [[0, 1], [2]])

    assert _max_grad_error(new, ref) <= 1e-6
    assert _max_grad_error(old, ref) > 1e-6
    # Every encoder/decoder/codebook parameter that received a gradient in
    # the reference is present in the fixed path.
    assert set(new) == set(ref)
    assert set(ref) <= set(old)


def test_1_plus_2_matches_the_single_batch_equal_weight_reference():
    base = _model()
    ref_model, _, _, ref = _new_run(base, [[0, 1, 2]])
    new_model, _, _, new = _new_run(base, [[0], [1, 2]])
    old_model, old = _old_run(base, [[0], [1, 2]])

    assert _max_grad_error(new, ref) <= 1e-6
    assert _max_grad_error(old, ref) > 1e-6
    assert set(new) == set(ref)
    assert set(ref) <= set(old)


def test_uniform_chunking_is_unchanged_and_matches_the_reference():
    base = _model()
    ref_model, ref_losses, ref_recons, ref = _new_run(base, [[0, 1, 2]])
    new_model, new_losses, new_recons, new = _new_run(base, [[0], [1], [2]])
    old_model, old = _old_run(base, [[0], [1], [2]])

    assert _max_grad_error(new, ref) <= 1e-6
    assert _max_grad_error(old, ref) <= 1e-6
    # The logged per-chunk means are unchanged for equal chunks.
    assert math.isclose(ref_recons[0], sum(new_recons) / 3.0, abs_tol=1e-6)
    assert set(new) == set(ref)


def test_weighted_reconstruction_and_quantization_values_match():
    base = _model()
    criterion = _criterion()
    reference_model = copy.deepcopy(base)
    reference_model.zero_grad(set_to_none=True)
    dataset = TensorDataset(_data())
    reference_batch = torch.stack([dataset[i][0] for i in range(N_ITEMS)])
    reconstructed, parts, _, _ = reference_model(reference_batch)
    reference_loss, reference_parts = criterion(reconstructed, reference_batch, parts)

    # The new accumulation returns the chunk means; recombine them with the
    # same item counts and compare both terms with the single-batch values.
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    batches = [[0], [1, 2]]
    loader = _loader(batches)
    losses, recons = train_rqvae.accumulate_rqvae_chunks(
        model, loader, criterion, DEVICE, N_ITEMS, epoch=1)
    sizes = [1, 2]
    weighted_recon = sum(r * b for r, b in zip(recons, sizes)) / N_ITEMS
    assert math.isclose(weighted_recon, float(reference_parts["reconstruction"]),
                        abs_tol=1e-6)
    assert math.isclose(sum(l * b for l, b in zip(losses, sizes)) / N_ITEMS,
                        float(reference_loss), abs_tol=1e-6)
    assert float(reference_parts["quantization"]) >= 0.0
