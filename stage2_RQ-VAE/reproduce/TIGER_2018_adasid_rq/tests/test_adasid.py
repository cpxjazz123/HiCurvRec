"""Issue #790: AdaSID's paper equations on the real RQ-VAE path.

The candidate is compared with an independent scalar/loop reference for the
overlap depth, candidate set, cosine hinge, semantic gate, signature load,
strengthening, schedules, InfoNCE and the combined encoder/quantizer gradient.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import adasid  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


def _reference(z: torch.Tensor, sids: torch.Tensor) -> dict[str, object]:
    n, levels = sids.shape
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            depth = sum(int(sids[i, l] == sids[j, l]) for l in range(levels))
            if depth > 0:
                pairs.append((i, j, depth))
    if not pairs:
        return {"loss": z.sum() * 0.0, "pairs": [], "gate": [], "a": [], "ell": []}
    rows = torch.tensor([p[0] for p in pairs])
    cols = torch.tensor([p[1] for p in pairs])
    depths = torch.tensor([p[2] for p in pairs])
    sim = torch.stack([torch.dot(F.normalize(z[i], dim=0), F.normalize(z[j], dim=0))
                       for i, j, _ in pairs])
    margins = torch.where(depths == levels,
                          torch.full_like(sim, adasid.MARGIN_FULL),
                          torch.full_like(sim, adasid.MARGIN_PARTIAL))
    ell = F.relu(margins - (1.0 - sim))
    gate = torch.tensor([float(sim[k].detach()) >= adasid.ETA[d - 1]
                         for k, (_, _, d) in enumerate(pairs)])
    signatures = [tuple(int(sids[i, l] == sids[j, l]) for l in range(levels))
                  for i, j, _ in pairs]
    loads = [sum(1 for other in signatures if other == sig) for sig in signatures]
    a = torch.tensor([adasid.F_MIN + (adasid.F_MAX - adasid.F_MIN) *
                      (1.0 - math.exp(-adasid.ALPHA * c / adasid.D_MAX))
                      for c in loads])
    raw = a * (~gate).double() * ell
    return {
        "loss": raw.sum() / n,
        "pairs": pairs,
        "sim": sim,
        "ell": ell,
        "gate": gate,
        "a": a,
        "loads": loads,
    }


def _small_batch(seed: int = 4):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(5, 6, generator=gen, dtype=torch.float64, requires_grad=True)
    sids = torch.tensor([
        [1, 2, 3],
        [1, 2, 4],
        [1, 5, 3],
        [6, 7, 8],
        [9, 9, 9],
    ], dtype=torch.long)
    return z, sids


def test_overlap_depth_and_candidate_set_match_the_loops():
    _, sids = _small_batch()
    ref = _reference(torch.zeros(5, 6, dtype=torch.float64), sids)
    idx, depth = adasid.candidate_pairs(sids)
    got = {(int(i), int(j)): int(depth[i, j]) for i, j in idx}
    want = {(i, j): d for i, j, d in ref["pairs"]}
    assert got == want
    assert all(d == sum(int(sids[i, l] == sids[j, l]) for l in range(3))
               for (i, j), d in got.items())


def test_full_pipeline_matches_independent_reference():
    z, sids = _small_batch()
    ref = _reference(z, sids)
    loss, stats = adasid.collision_loss(z, sids)
    assert abs(float(loss.detach()) - float(ref["loss"])) < 1e-12
    assert stats["pairs"] == len(ref["pairs"])
    assert abs(stats["g_mean"] - float(ref["gate"].float().mean())) < 1e-12
    assert abs(stats["a_mean"] - float(ref["a"].mean())) < 1e-12


def test_semantic_gate_makes_an_admissible_pair_strictly_zero():
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    sids = torch.tensor([[1, 2, 3], [1, 2, 3]], dtype=torch.long)
    loss, stats = adasid.collision_loss(z, sids)
    assert stats["pairs"] == 1.0 and stats["g_mean"] == 1.0
    assert float(loss) == 0.0
    loss.backward()
    assert torch.count_nonzero(z.grad) == 0


def test_nonzero_collision_penalty_in_the_retained_band():
    # Full overlap: margin 0.8, eta_3 0.30. cos=0.25 is semantically below
    # the gate but inside the hinge, so the pair is retained with ell=0.05.
    z = torch.tensor([[1.0, 0.0], [0.25, math.sqrt(1.0 - 0.25 ** 2)]],
                     dtype=torch.float64, requires_grad=True)
    sids = torch.tensor([[1, 2, 3], [1, 2, 3]], dtype=torch.long)
    loss, stats = adasid.collision_loss(z, sids)
    assert stats["pairs"] == 1.0 and stats["g_mean"] == 0.0
    assert abs(float(loss) - 0.05 * float(adasid.strengthen(torch.tensor([1.0]))) / 2.0) < 1e-12
    loss.backward()
    assert torch.count_nonzero(z.grad) > 0


def test_load_strengthening_is_bounded_and_monotone():
    c = torch.tensor([1.0, 2.0, 4.0, 16.0, 64.0])
    a = adasid.strengthen(c)
    assert torch.all(a > adasid.F_MIN) and torch.all(a < adasid.F_MAX)
    assert torch.all(a[1:] > a[:-1])


def test_progress_weights_are_paper_schedules():
    assert adasid.lambda_col(0.0) == 1.0
    assert abs(adasid.lambda_col(1.0) - adasid.LAMBDA_COL_MIN) < 1e-12
    assert adasid.lambda_cf(0.0) == 0.0
    assert adasid.lambda_cf(1.0) == adasid.LAMBDA_CF_MAX
    vals = [adasid.lambda_col(t) for t in (0.0, 0.25, 0.5, 1.0)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert adasid.progress(0, 1000) == 0.0
    assert adasid.progress(1000, 1000) == 1.0


def test_info_nce_matches_reference_and_reaches_both_sides():
    torch.manual_seed(0)
    q = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(6, 4, dtype=torch.float64)
    proj = torch.eye(4, dtype=torch.float64)
    got = adasid.info_nce(q, teacher, proj)
    want = F.cross_entropy(q @ proj.t() @ teacher.t(), torch.arange(6))
    assert torch.allclose(got, want, atol=1e-12)
    got.backward()
    assert torch.count_nonzero(q.grad) > 0


def test_combined_gradient_matches_independent_autograd():
    torch.manual_seed(2)
    z = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    quantized = (z.detach() + 0.1 * torch.randn(5, 6, dtype=torch.float64)).requires_grad_(True)
    teacher = torch.randn(5, 6, dtype=torch.float64)
    proj = torch.eye(6, dtype=torch.float64)
    sids = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 5, 3], [6, 7, 8], [9, 9, 9]])
    tau = 0.4
    got = (adasid.lambda_col(tau) * adasid.collision_loss(z, sids)[0]
           + adasid.lambda_cf(tau) * adasid.info_nce(quantized, teacher, proj))
    got.backward()
    z_ref = z.detach().clone().requires_grad_(True)
    q_ref = quantized.detach().clone().requires_grad_(True)
    ref = (adasid.lambda_col(tau) * _reference(z_ref, sids)["loss"]
           + adasid.lambda_cf(tau) * F.cross_entropy(
               q_ref @ proj.t() @ teacher.t(), torch.arange(5)))
    ref.backward()
    assert abs(float(got.detach()) - float(ref.detach())) < 1e-12
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-12)
    assert torch.allclose(quantized.grad, q_ref.grad, atol=1e-12)


def _real_model():
    config = SimpleNamespace(
        hidden_sizes=[32, 16], codebook_dim=8, codebook_num=3, codebook_size=16,
        vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=10, dropout=0.0,
    )
    torch.manual_seed(3)
    from model.model import RQVAE
    return RQVAE(config, in_dim=24)


def test_real_forward_exposes_latent_and_quantized_without_changing_default():
    model = _real_model()
    x = torch.randn(8, 24)
    default = model(x)
    assert len(default) == 4
    full = model(x, return_latent=True)
    assert len(full) == 6
    assert torch.equal(default[3], full[3])
    assert torch.equal(default[0], full[0])
    assert full[4].shape == (8, 8) and full[5].shape == (8, 8)


def test_real_rqvae_aux_reaches_encoder_and_quantizer():
    model = _real_model()
    x = torch.randn(10, 24)
    reconstructed, quant_loss, _, sids, z, quantized = model(x, return_latent=True)
    teacher = torch.randn(10, 8)
    proj = torch.eye(8)
    aux = (adasid.lambda_col(0.5) * adasid.collision_loss(z, sids)[0]
           + adasid.lambda_cf(0.5) * adasid.info_nce(quantized, teacher, proj))
    (F.mse_loss(reconstructed, x) + quant_loss + aux).backward()
    encoder_grad = sum(p.grad.abs().sum().item() for p in model.encoder.parameters())
    codebook_grad = sum(p.grad.abs().sum().item() for p in model.rq.vq_layers.parameters())
    assert encoder_grad > 0.0 and codebook_grad > 0.0


# --------------------------------------------------------------------------- #
# Issue #829: paper-native schedule coefficients, per-batch updates and the
# v2 scale-audit / dynamics contracts.
# --------------------------------------------------------------------------- #
def test_lambda_constants_are_the_paper_candidate_values():
    # Paper implementation details: lambda_col_min in {0.05, 0.02} and
    # lambda_cf_max in {0.25, 0.35}; 0.05/0.25 are the recorded choices.
    assert adasid.LAMBDA_COL_MIN in (0.05, 0.02)
    assert adasid.LAMBDA_CF_MAX in (0.25, 0.35)
    assert adasid.LAMBDA_COL_MIN == 0.05
    assert adasid.LAMBDA_CF_MAX == 0.25


def test_config_has_the_frozen_schedule_budget():
    from train_config import load_train_config

    tree = Path(__file__).resolve().parents[1]
    config = load_train_config(tree / "config/train_config.json")
    assert config.SCHEDULE_EPOCHS == 1000
    assert config.EPOCHS == 1000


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

        def forward(self, batch, return_latent=True):
            zero = self.weight * 0.0
            out = batch * self.weight
            return (out, zero, 0,
                    torch.zeros(batch.shape[0], 3, dtype=torch.long), out, out)

        def compute_loss(self, embeddings, reconstructed, quant_loss):
            recon = (reconstructed - embeddings).pow(2).mean()
            return recon + quant_loss, recon

    class FakeAux:
        def loss(self, z, sids, quantized, item_ids, tau):
            zero = z.sum() * 0.0
            return zero, {"l_col": 0.0, "l_cf": 0.0, "pairs": 0.0,
                          "g_mean": 0.0, "a_mean": 0.0, "lambda_col": 1.0,
                          "lambda_cf": 0.0, "tau": tau}, {"collision": zero, "cf": zero}

    loader = [(torch.ones(4, 2), torch.arange(4)) for _ in range(3)]
    model = FakeModel()
    optimizer = CountingOptimizer(model.parameters(), lr=0.1)
    scheduler = CountingScheduler()
    _, steps = trainer.train_epoch(
        model, FakeAux(), loader, optimizer, scheduler, torch.device("cpu"),
        epoch_items=12, grad_clip=0.0, total_steps=3)
    assert steps == 3
    assert optimizer.step_calls == 3
    assert scheduler.step_calls == 3


def test_codebook_diagnostics_match_an_independent_reference():
    torch.manual_seed(4)
    codebook = torch.randn(8, 4)
    tokens = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    diagnostics = adasid.codebook_diagnostics(tokens, [codebook], sigma2=0.5)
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
