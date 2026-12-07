"""LETTER regularisers: paper formulas, batch binding and gradient assembly.

#357/#656 fixed Eq. (3)/(4); #676 removed the extra gradient scale; #677 ties
both terms to the real training batch and its single RQ forward.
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


def _sample():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    model.eval()
    torch.manual_seed(1)
    emb = torch.randn(300, 32)
    ids = torch.arange(17, 81)
    return model, emb, ids


def _fixed_labels(aux, model):
    labels = np.arange(64) // 8
    aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
    aux._labels_epoch = 1


def _aux(model, emb):
    aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    _fixed_labels(aux, model)
    return aux


def _forward(model, emb, ids):
    return model(emb[ids], return_quantized=True)


def test_constrained_labels_match_the_author_solver():
    import json

    fixture = json.loads((TREE / "tests" / "fixtures" / "letter_reference_labels.json").read_text())
    for key, item in fixture.items():
        rng = np.random.default_rng(int(item["codebook_seed"]))
        codebook = torch.from_numpy(rng.normal(size=(256, 32)))
        labels = l2.constrained_labels(codebook, n_clusters=10)
        reference = np.array(item["labels"], dtype=np.int64)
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


def test_collab_loss_uses_the_author_raw_inner_product():
    """Issue #656: paper Eq. (3) and rqvae.py::CF_loss are a raw-dot-product CE."""
    torch.manual_seed(0)
    q = torch.randn(4, 32)
    h = torch.randn(4, 64)
    proj = torch.linalg.qr(torch.randn(64, 32)).Q
    got = l2.collab_loss(q, h, proj)
    expected = F.cross_entropy((q @ proj.t()) @ h.t(), torch.arange(4))
    assert torch.allclose(got, expected, atol=1e-6)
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


def test_auxiliary_loss_uses_the_batch_ids_and_its_quantisation():
    """Issue #677: Eq. (3) reads this micro-batch's CF rows and RQ output."""
    model, emb, ids = _sample()
    aux = _aux(model, emb)
    _, _, _, tokens, quantized = _forward(model, emb, ids)
    _, stats, _ = aux.auxiliary_loss(model, ids, quantized, tokens, epoch=1)
    with torch.no_grad():
        expected = l2.collab_loss(quantized, aux.collab[ids], aux.proj_weight)
    assert abs(stats["collab"] - float(expected)) < 1e-6
    # A witness row outside the training micro-batch gives a different Eq. (3).
    witness = torch.arange(81, 145)
    with torch.no_grad():
        other = l2.collab_loss(quantized, aux.collab[witness], aux.proj_weight)
    assert abs(stats["collab"] - float(other)) > 1e-3
    # The diversity indices are the tokens from this forward, not a resampled batch.
    changed = tokens.clone()
    changed[:, 0] = (changed[:, 0] + 1) % 64
    _, stats_changed, _ = _aux(model, emb).auxiliary_loss(
        model, ids, quantized, changed, epoch=1)
    assert abs(stats["div"] - stats_changed["div"]) > 1e-6


def test_auxiliary_loss_gradients_reach_encoder_and_codebook():
    model, emb, ids = _sample()
    aux = _aux(model, emb)
    _, _, _, tokens, quantized = _forward(model, emb, ids)
    loss, stats, _ = aux.auxiliary_loss(model, ids, quantized, tokens, epoch=1)
    loss.backward()
    assert stats["collab"] > 0.0 and stats["div"] > 0.0
    encoder = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
                  if p.grad is not None)
    codebook = sum(float(p.grad.abs().sum()) for layer in model.rq.vq_layers
                   for p in layer.parameters() if p.grad is not None)
    assert encoder > 0.0 and codebook > 0.0


def test_joint_backward_equals_the_author_weighted_sum():
    """Issue #677: one backward over base + COEFF_COLLAB*Eq.(3) + COEFF_DIV*mean Eq.(4)."""
    import train_rqvae as entry

    model, emb, ids = _sample()
    aux = _aux(model, emb)
    reconstructed, parts, _, tokens, quantized = _forward(model, emb, ids)
    base, _ = entry.CRITERION(reconstructed, emb[ids], parts)
    aux_loss, stats, _ = aux.auxiliary_loss(model, ids, quantized, tokens, epoch=1)
    (base + aux_loss).backward()

    torch.manual_seed(0)
    reference = RQVAE(_cfg(), in_dim=32)
    reference.eval()
    reconstructed, parts, _, tokens, quantized = _forward(reference, emb, ids)
    base_ref, _ = entry.CRITERION(reconstructed, emb[ids], parts)
    ref_aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    _fixed_labels(ref_aux, reference)
    collab = l2.collab_loss(quantized, ref_aux.collab[ids], ref_aux.proj_weight)
    div = 0.0
    for level, layer in enumerate(reference.rq.vq_layers):
        div = div + l2.level_diversity(None, layer, tokens[:, level],
                                       ref_aux._labels[id(layer)], ref_aux.rng)
    div = div / len(reference.rq.vq_layers)
    (base_ref + l2.COEFF_COLLAB * collab + l2.COEFF_DIV * div).backward()
    for p, q in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6, rtol=0)


def test_labels_refresh_at_epoch_entry():
    model, emb, ids = _sample()
    aux = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    _, _, _, tokens, quantized = _forward(model, emb, ids)
    aux.auxiliary_loss(model, ids, quantized, tokens, epoch=1)
    first = {k: v.copy() for k, v in aux._labels.items()}
    assert aux._labels_epoch == 1
    with torch.no_grad():
        for layer in model.rq.vq_layers:
            layer.embed.weight.add_(0.25 * torch.randn_like(layer.embed.weight))
    _, _, _, tokens, quantized = _forward(model, emb, ids)
    aux.auxiliary_loss(model, ids, quantized, tokens, epoch=2)
    assert aux._labels_epoch == 2
    refreshed = {k: v.copy() for k, v in aux._labels.items()}
    assert any(not np.array_equal(first[k], refreshed[k]) for k in first)


# --------------------------------------------------------------------------- #
# Issue #824: align LETTER to the official RQ-VAE script and add the v2
# per-batch / scale-audit / dynamics contracts.
# --------------------------------------------------------------------------- #
def test_config_matches_the_official_letter_training_script():
    from train_config import load_train_config

    config = load_train_config(TREE / "config/train_config.json")
    assert config.BATCH_SIZE_PER_RANK == 1024
    assert config.LR == 1e-3
    assert config.WEIGHT_DECAY == 1e-4
    assert config.BETA == 0.25
    assert config.WARMUP_EPOCHS == 0
    assert config.LR_SCHEDULE == "none"
    assert config.SCHEDULE_EPOCHS == 1000


def test_aux_coefficients_match_the_official_alpha_beta():
    # train_tokenizer.sh: --alpha 0.01 (CF) and --beta 0.0001 (diversity);
    # RQ-VAE's commitment mu stays at the code default 0.25.
    assert l2.COEFF_COLLAB == 0.01
    assert l2.COEFF_DIV == 0.0001
    identity = l2.LetterAux(REPO, "TIGER_2018_letter5_rq", torch.randn(20, 32),
                            torch.device("cpu"), 1, 0).identity()
    assert identity["temperature"] == 1.0
    assert identity["coeff_collab"] == 0.01
    assert identity["coeff_div"] == 0.0001


def test_train_epoch_steps_optimizer_once_per_batch():
    import train_rqvae as trainer

    class CountingOptimizer(torch.optim.SGD):
        def __init__(self, parameters, lr):
            super().__init__(parameters, lr=lr)
            self.step_calls = 0

        def step(self, *args, **kwargs):
            self.step_calls += 1
            return super().step(*args, **kwargs)

    class CountingScheduler:
        def __init__(self):
            self.step_calls = 0

        def step(self):
            self.step_calls += 1

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, batch, return_quantized=True):
            zero = self.weight * 0.0
            out = batch * self.weight
            return (out, [(zero, zero)], 0,
                    torch.zeros(batch.shape[0], 3, dtype=torch.long), out)

    def criterion(reconstructed, target, quant_parts):
        recon = (reconstructed - target).pow(2).mean()
        quant = quant_parts[0][0] + quant_parts[0][1]
        return recon + quant, {"reconstruction": recon, "quantization": quant}

    class FakeAux:
        def auxiliary_loss(self, model, ids, quantized, tokens, epoch=None):
            zero = quantized.sum() * 0.0
            return zero, {"collab": 0.0, "div": 0.0}, {"collab": zero, "div": zero}

    loader = [(torch.ones(4, 2), torch.arange(4)) for _ in range(3)]
    model = FakeModel()
    optimizer = CountingOptimizer(model.parameters(), lr=0.1)
    scheduler = CountingScheduler()
    _, steps = trainer.train_epoch(
        model, criterion, FakeAux(), loader, optimizer, scheduler,
        torch.device("cpu"), epoch_items=12, grad_clip=0.0, epoch=1)
    assert steps == 3
    assert optimizer.step_calls == 3
    assert scheduler.step_calls == 3


def test_codebook_diagnostics_match_an_independent_reference():
    torch.manual_seed(4)
    codebook = torch.randn(8, 4)
    tokens = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    diagnostics = l2.codebook_diagnostics(tokens, [codebook], sigma2=0.5)
    level = diagnostics["levels"][0]

    counts = torch.bincount(tokens[:, 0], minlength=codebook.shape[0]).double()
    prior = counts / counts.sum()
    centers = codebook.double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    overlap = (prior[:, None] * prior[None, :]
               * torch.exp(-distances / (4.0 * 0.5))).sum()
    entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()

    assert level["used_codes"] == 5
    assert abs(level["O_pi"] - float(overlap)) < 1e-12
    assert abs(level["K_eff"] - float(1.0 / overlap)) < 1e-9
    assert abs(level["perplexity"] - float(entropy.exp())) < 1e-9
