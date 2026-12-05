"""Issue #357: LETTER Eq. (4) constrained-clustering contrastive diversity.

The reference implementation is LETTER's ``vq.py::constrained_km`` + ``diversity_loss_main_entry``:
capacity-constrained k-means over the codebook, same-cluster positive sampling (never the selected
codeword), quantised-vector logits with the current codeword masked, cross-entropy against the
sampled positive.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
sys.path.insert(0, str(TREE))
import letter2 as l2  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_constrained_labels_match_the_author_solver():
    import json

    fixture = json.loads((TREE / "tests" / "fixtures" / "letter_reference_labels.json").read_text())
    for key, item in fixture.items():
        rng = np.random.default_rng(int(item["codebook_seed"]))
        codebook = torch.from_numpy(rng.normal(size=(256, 32)))
        labels = l2.constrained_labels(codebook, n_clusters=10)
        reference = np.array(item["labels"], dtype=np.int64)
        # The author solver's labels reproduced exactly (same seeds and configuration).
        assert np.array_equal(labels, reference), key
        counts = np.bincount(labels, minlength=10)
        assert counts.min() >= 10 and counts.max() <= 60


def test_eq4_masks_self_and_samples_same_cluster():
    codebook = torch.tensor([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]])
    labels = np.array([0, 0, 1, 1])
    x_q = torch.tensor([[0.05, 0.0], [10.05, 0.0]])
    indices = torch.tensor([0, 2])
    rng = np.random.default_rng(42)
    loss = l2.eq4_diversity(x_q, indices, codebook, labels, np.random.default_rng(42))
    # Reference: recompute with the same seeded positives.
    pos = []
    for i in indices.tolist():
        members = np.nonzero(labels == labels[i])[0]
        others = [int(m) for m in members if int(m) != int(i)]
        pos.append(others[int(rng.integers(len(others)))])
    assert all(p != int(i) for p, i in zip(pos, indices.tolist()))
    assert all(labels[p] == labels[i] for p, i in zip(pos, indices.tolist()))
    logits = x_q @ codebook.t()
    mask = torch.zeros_like(logits)
    mask[torch.arange(2), indices] = 1e12
    ref = F.cross_entropy(logits - mask, torch.tensor(pos))
    assert torch.allclose(loss, ref, atol=1e-6)
    # The selected codeword contributes no probability mass.
    probs = (logits - mask).softmax(-1)
    assert probs[0, 0] < 1e-6 and probs[1, 2] < 1e-6


def test_eq4_reaches_encoder_and_codebook_gradients():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()   # the base gradient must stay intact
    before = {id(p): p.grad.detach().clone() for p in model.parameters() if p.grad is not None}
    stats = aux.step(model)
    assert np.isfinite(stats["div"]) and stats["div"] > 0.0

    def delta(params):
        total = 0.0
        for p in params:
            assert p.grad is not None
            base = before.get(id(p))
            step = p.grad.detach() - base if base is not None else p.grad.detach()
            total += float(step.abs().sum())
        return total

    assert delta(list(model.encoder.parameters())) > 0.0
    assert delta([p for layer in model.rq.vq_layers for p in layer.parameters()]) > 0.0
    assert aux.proj_weight.grad_fn is None and aux.proj_weight.shape == (64, 32)
    assert not aux.proj_weight.requires_grad


def test_labels_refresh_at_epoch_entry():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    aux.step(model, epoch=1)
    first = {k: v.copy() for k, v in aux._labels.items()}
    assert aux._labels_epoch == 1
    with torch.no_grad():
        for layer in model.rq.vq_layers:
            layer.embed.weight.add_(0.25 * torch.randn_like(layer.embed.weight))
    aux.step(model, epoch=2)
    assert aux._labels_epoch == 2
    refreshed = {k: v.copy() for k, v in aux._labels.items()}
    assert any(not np.array_equal(first[k], refreshed[k]) for k in first)


def test_collab_loss_uses_the_author_raw_inner_product():
    """Issue #656: paper Eq. (3) and rqvae.py::CF_loss are a raw-dot-product CE."""
    torch.manual_seed(0)
    q = torch.randn(4, 32)
    h = torch.randn(4, 64)
    proj = torch.linalg.qr(torch.randn(64, 32)).Q
    got = l2.collab_loss(q, h, proj)
    expected = F.cross_entropy((q @ proj.t()) @ h.t(), torch.arange(4))
    assert torch.allclose(got, expected, atol=1e-6)
    # The old normalized/temperature-0.07 shape is a different objective.
    legacy = F.cross_entropy(
        F.normalize(q @ proj.t(), dim=-1) @ F.normalize(h, dim=-1).t() / 0.07,
        torch.arange(4))
    assert abs(float(got) - float(legacy)) > 1e-3


def test_level_diversity_gradient_is_codebook_only():
    """Issue #656: the author computes Eq. (4) from embedding(indices), pre-STE."""
    torch.manual_seed(0)
    layer = SimpleNamespace(embed=torch.nn.Embedding(8, 4))
    with torch.no_grad():
        layer.embed.weight.copy_(torch.randn(8, 4))
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    indices = torch.tensor([0, 1])
    residual = torch.randn(2, 4, requires_grad=True)
    loss = l2.level_diversity(residual, layer, indices, labels, np.random.default_rng(42))
    loss.backward()
    assert residual.grad is None or float(residual.grad.abs().sum()) == 0.0
    assert layer.embed.weight.grad is not None
    assert float(layer.embed.weight.grad.abs().sum()) > 0.0


def test_collab_uses_the_batch_cf_rows():
    """Issue #656: author CE is over the in-batch CF embeddings, not the catalogue."""
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    model.eval()
    emb = torch.randn(300, 32)
    aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    items = torch.arange(17, 17 + 64)
    aux.next_batch = lambda: items.numpy()
    stats = aux.step(model, epoch=1)
    with torch.no_grad():
        q, _, _, _ = model.rq(model.encoder(emb[items]))
        ref = l2.collab_loss(q, aux.collab[items], aux.proj_weight)
    assert abs(stats["collab"] - float(ref)) < 1e-5


def _fixed_aux(model, emb, items, n_codes=64):
    aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    aux.next_batch = lambda: items.numpy()
    labels = np.arange(n_codes) // (n_codes // 8)
    aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
    aux._labels_epoch = 1
    return aux


def _snapshot(model):
    return {id(p): (None if p.grad is None else p.grad.detach().clone())
            for p in model.parameters()}


def _grad_delta(params, before):
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        base = before.get(id(p))
        total += float((p.grad.detach() - (base if base is not None
                                            else torch.zeros_like(p.grad))).abs().sum())
    return total


def _two_models():
    torch.manual_seed(0)
    candidate = RQVAE(_cfg(), in_dim=32)
    torch.manual_seed(0)
    reference = RQVAE(_cfg(), in_dim=32)
    candidate.eval()
    reference.eval()
    torch.manual_seed(1)
    emb = torch.randn(300, 32)
    items = torch.arange(11, 75)
    return candidate, reference, emb, items


def _base_gradient(model, emb, items):
    """The real training-loss gradient the optimiser already holds before the aux step."""
    import train_rqvae as entry

    batch = emb[items]
    reconstructed, quant_parts, _, _ = model(batch)
    loss, _ = entry.CRITERION(reconstructed, batch, quant_parts)
    loss.backward()


def _reference_weighted_aux_grads(model, aux):
    """Independent reference: COEFF_COLLAB * Eq.(3) + COEFF_DIV * mean Eq.(4)."""
    idx = aux.next_batch()
    items = torch.from_numpy(idx.astype(np.int64)).to(aux.device)
    z = model.encoder(aux.embeddings[items])
    q, _, _, _ = model.rq(z)
    collab = l2.collab_loss(q, aux.collab[items], aux.proj_weight)
    residuals = aux.level_residuals(model, z)
    div = 0.0
    for layer, r in zip(model.rq.vq_layers, residuals):
        indices = layer._indices(layer._distances(r), False)
        div = div + l2.level_diversity(r, layer, indices, aux._labels[id(layer)], aux.rng)
    div = div / len(residuals)
    loss = l2.COEFF_COLLAB * collab + l2.COEFF_DIV * div
    params = list(model.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return {id(p): g for p, g in zip(params, grads) if g is not None}


def _assert_weighted_sum(candidate, reference, reference_aux_grads):
    for pc, pr in zip(candidate.parameters(), reference.parameters()):
        extra = reference_aux_grads.get(id(pr))
        expected = pr.grad if extra is None else pr.grad + extra
        assert torch.allclose(pc.grad, expected, atol=1e-6, rtol=0), (
            "candidate gradient is not base + COEFF_COLLAB*collab + COEFF_DIV*div")


def test_letter_aux_step_runs_at_the_first_and_later_epochs():
    """Issue #676 keeps the #674 property: no epoch gate."""
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    model.eval()
    emb = torch.randn(300, 32)
    items = torch.arange(11, 75)
    aux = _fixed_aux(model, emb, items)
    model.encoder(emb[items]).pow(2).mean().backward()
    first = aux.step(model, epoch=1)
    second = aux.step(model, epoch=2)
    assert first["collab"] > 0.0 and first["div"] > 0.0
    assert second["collab"] > 0.0 and second["div"] > 0.0


def test_aux_gradients_are_base_plus_the_weighted_regularisers():
    """Issue #676: no 10%-of-native scale and no extra weight on top of the coefficients."""
    candidate, reference, emb, items = _two_models()
    _base_gradient(candidate, emb, items)
    _base_gradient(reference, emb, items)
    aux = _fixed_aux(candidate, emb, items)
    ref_aux = _fixed_aux(reference, emb, items)
    stats = aux.step(candidate, epoch=1)
    assert stats["collab"] > 0.0 and stats["div"] > 0.0
    _assert_weighted_sum(candidate, reference, _reference_weighted_aux_grads(reference, ref_aux))


def test_aux_gradients_survive_a_near_zero_encoder_base_gradient():
    """Issue #676: a zero native encoder norm must not zero the diversity codebook gradient."""
    candidate, reference, emb, items = _two_models()
    _base_gradient(candidate, emb, items)
    _base_gradient(reference, emb, items)
    for p in candidate.encoder.parameters():
        p.grad = torch.zeros_like(p.grad)
    for p in reference.encoder.parameters():
        p.grad = torch.zeros_like(p.grad)
    aux = _fixed_aux(candidate, emb, items)
    ref_aux = _fixed_aux(reference, emb, items)
    aux.step(candidate, epoch=1)
    reference_aux_grads = _reference_weighted_aux_grads(reference, ref_aux)
    _assert_weighted_sum(candidate, reference, reference_aux_grads)
    codebook = [p for layer in candidate.rq.vq_layers for p in layer.parameters()]
    reference_codebook = [p for layer in reference.rq.vq_layers for p in layer.parameters()]
    assert sum(float(g.abs().sum()) for p, g in ((pr, reference_aux_grads[id(pr)])
                                                for pr in reference_codebook)
               if g is not None) > 0.0
    assert any(float(p.grad.abs().sum()) > 0.0 for p in codebook)
