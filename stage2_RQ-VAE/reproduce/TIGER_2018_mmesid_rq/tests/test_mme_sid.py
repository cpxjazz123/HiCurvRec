"""MME-SID mechanism tests: MK-MMD, InfoNCE, dual RQ and reload.

Reference implementations follow the two files cited in the issue:

* ``tllib/modules/kernels.py`` + ``tllib/alignment/dan.py`` for MK-MMD;
* ``info_nce/__init__.py`` for the default in-batch InfoNCE.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mme_sid  # noqa: E402
from model import RQVAE  # noqa: E402


def ref_gaussian(features: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    l2 = ((features.unsqueeze(0) - features.unsqueeze(1)) ** 2).sum(2)
    sigma_square = alpha * torch.mean(l2.detach())
    return torch.exp(-l2 / (2 * sigma_square))


def ref_index(batch_size: int) -> torch.Tensor:
    matrix = torch.zeros(2 * batch_size, 2 * batch_size)
    for i in range(batch_size):
        for j in range(batch_size):
            if i != j:
                matrix[i, j] = 1.0 / float(batch_size * (batch_size - 1))
                matrix[i + batch_size, j + batch_size] = 1.0 / float(batch_size * (batch_size - 1))
            matrix[i, j + batch_size] = -1.0 / float(batch_size * batch_size)
            matrix[i + batch_size, j] = -1.0 / float(batch_size * batch_size)
    return matrix


def ref_mkmmd(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    n = source.shape[0]
    features = torch.cat([source, target], dim=0)
    return (ref_gaussian(features) * ref_index(n)).sum() + 2.0 / float(n - 1)


def ref_info_nce(query: torch.Tensor, positive: torch.Tensor,
                 temperature: float = 0.1) -> torch.Tensor:
    query = F.normalize(query, dim=-1)
    positive = F.normalize(positive, dim=-1)
    logits = query @ positive.t()
    labels = torch.arange(query.shape[0], device=query.device)
    return F.cross_entropy(logits / temperature, labels)


def make_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_sizes=(6,),
        codebook_num=3,
        codebook_size=(8, 8, 8),
        codebook_dim=4,
        dropout=0.0,
        beta=0.25,
        vq_type="vq",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=0.003,
        sk_iters=2,
    )


def ref_residual_rq(x: torch.Tensor, layers) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = x
    quantized_total = torch.zeros_like(x)
    losses = []
    tokens = []
    for layer in layers:
        weight = layer.get_code_embs().detach()
        distances = (
            residual.pow(2).sum(1, keepdim=True)
            - 2 * residual @ weight.t()
            + weight.pow(2).sum(1, keepdim=True).t()
        )
        indices = torch.argmin(distances, dim=-1)
        quantized = F.embedding(indices, weight)
        losses.append(
            F.mse_loss(quantized, residual.detach())
            + float(layer.beta) * F.mse_loss(residual, quantized.detach())
        )
        residual = residual - quantized
        quantized_total = quantized_total + quantized
        tokens.append(indices)
    return quantized_total, torch.stack(losses).mean(), torch.stack(tokens, dim=-1)


def test_mkmmd_matches_reference_forward_and_grad():
    torch.manual_seed(3)
    source_a = torch.randn(6, 5, requires_grad=True)
    target_a = torch.randn(6, 5, requires_grad=True)
    source_b = source_a.detach().clone().requires_grad_()
    target_b = target_a.detach().clone().requires_grad_()

    candidate = mme_sid.MultipleKernelMaximumMeanDiscrepancy(
        [mme_sid.GaussianKernel(alpha=0.5)]
    )
    loss = candidate(source_a, target_a)
    loss.backward()
    expected = ref_mkmmd(source_b, target_b)
    expected.backward()

    assert torch.allclose(loss, expected, atol=1e-6, rtol=0)
    assert torch.allclose(source_a.grad, source_b.grad, atol=1e-6, rtol=0)
    assert torch.allclose(target_a.grad, target_b.grad, atol=1e-6, rtol=0)


def test_infonce_matches_reference_forward_and_grad():
    torch.manual_seed(5)
    query_a = torch.randn(8, 4, requires_grad=True)
    key_a = torch.randn(8, 4, requires_grad=True)
    query_b = query_a.detach().clone().requires_grad_()
    key_b = key_a.detach().clone().requires_grad_()

    loss = mme_sid.info_nce(query_a, key_a)
    loss.backward()
    expected = ref_info_nce(query_b, key_b)
    expected.backward()

    assert torch.allclose(loss, expected, atol=1e-7, rtol=0)
    assert torch.allclose(query_a.grad, query_b.grad, atol=1e-7, rtol=0)
    assert torch.allclose(key_a.grad, key_b.grad, atol=1e-7, rtol=0)


def test_dual_branch_rq_forward_matches_independent_formula():
    torch.manual_seed(11)
    model = RQVAE(make_config(), in_dim=10, collab_dim=6)
    model.eval()
    main = torch.randn(9, 10)
    collab = torch.randn(9, 6)

    output = model(main, collab, return_latent=True)
    assert len(output) == 11
    main_out, main_loss, _, main_tokens, collab_out, collab_loss, _, _, _, _, _ = output
    assert main_out.shape == main.shape
    assert collab_out.shape == collab.shape
    assert main_tokens.shape == (9, 3)

    encoded = model.encoder(main)
    quantized, quant_loss, _, tokens = model.rq(encoded)
    ref_quantized, ref_loss, ref_tokens = ref_residual_rq(encoded, model.rq.vq_layers)
    assert torch.equal(tokens, ref_tokens)
    assert torch.allclose(quantized, ref_quantized, atol=1e-6, rtol=0)
    assert torch.allclose(quant_loss, ref_loss, atol=1e-6, rtol=0)

    collab_encoded = model.collab_encoder(collab)
    collab_q, collab_qloss, _, collab_tokens = model.collab_rq(collab_encoded)
    ref_collab_q, ref_collab_loss, ref_collab_tokens = ref_residual_rq(
        collab_encoded, model.collab_rq.vq_layers
    )
    assert torch.equal(collab_tokens, ref_collab_tokens)
    assert torch.allclose(collab_q, ref_collab_q, atol=1e-6, rtol=0)
    assert torch.allclose(collab_qloss, ref_collab_loss, atol=1e-6, rtol=0)


def test_total_loss_and_all_parameter_gradients_match_reference():
    torch.manual_seed(17)
    config = make_config()
    model = RQVAE(config, in_dim=10, collab_dim=6)
    reference = RQVAE(config, in_dim=10, collab_dim=6)
    reference.load_state_dict(model.state_dict())
    main = torch.randn(7, 10)
    collab = torch.randn(7, 6)

    output = model(main, collab, return_latent=True)
    (
        main_out, main_rq_loss, _, _, collab_out, collab_rq_loss, _, _, _, main_q, collab_q
    ) = output
    criterion = mme_sid.MMELoss()
    loss, stats, _terms = criterion(
        main_out, collab_out, main, collab, main_rq_loss, collab_rq_loss, main_q, collab_q
    )
    loss.backward()

    ref_output = reference(main, collab, return_latent=True)
    (
        ref_main_out, ref_main_rq, _, _, ref_collab_out, ref_collab_rq, _, _, _, ref_main_q, ref_collab_q
    ) = ref_output
    ref_total = (
        mme_sid.RECON_WEIGHT * (ref_mkmmd(ref_main_out, main)
                                + ref_mkmmd(ref_collab_out, collab))
        + mme_sid.QUANT_LOSS_WEIGHT * (ref_main_rq + ref_collab_rq)
        + mme_sid.ALIGN_WEIGHT * ref_info_nce(ref_main_q, ref_collab_q)
    )
    ref_total.backward()

    assert torch.allclose(loss, ref_total, atol=2e-5, rtol=0)
    for name, parameter in model.named_parameters():
        other = dict(reference.named_parameters())[name]
        assert parameter.grad is not None, name
        assert torch.allclose(parameter.grad, other.grad, atol=2e-5, rtol=0), name
    assert stats["total"] == float(loss.detach())


def test_checkpoint_reload_preserves_semantic_sids():
    torch.manual_seed(23)
    model = RQVAE(make_config(), in_dim=10, collab_dim=6)
    model.eval()
    main = torch.randn(20, 10)
    collab = torch.randn(20, 6)
    model.init_codebook(main, collab, torch.device("cpu"))
    before = model.get_indices(main)

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = RQVAE(make_config(), in_dim=10, collab_dim=6)
    restored.load_state_dict(torch.load(buffer, map_location="cpu"))
    restored.eval()
    after = restored.get_indices(main)

    assert torch.equal(before, after)
    assert any(key.startswith("collab_") for key in model.state_dict())


# --------------------------------------------------------------------------- #
# Issue #819: align to the official MM-RQ-VAE training script and add the
# v2 per-batch / scale-audit / dynamics contracts.
# --------------------------------------------------------------------------- #
def test_config_matches_the_official_mm_rqvae_training_script():
    from train_config import load_train_config

    config = load_train_config(ROOT / "config/train_config.json")
    assert config.BATCH_SIZE_PER_RANK == 1024
    assert config.LR == 2e-4
    assert config.WEIGHT_DECAY == 1e-4
    assert config.BETA == 0.01
    assert config.OPTIMIZER == "AdamW"
    assert config.SCHEDULE_EPOCHS == 1000


def test_loss_weights_match_the_official_compute_loss():
    assert mme_sid.RECON_WEIGHT == 3.0
    assert mme_sid.QUANT_LOSS_WEIGHT == 1.0
    assert mme_sid.ALIGN_WEIGHT == 0.01
    assert mme_sid.MMD_ALPHA == 0.5
    assert mme_sid.INFONCE_TEMPERATURE == 0.1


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

        def forward(self, batch, collab, return_latent=True):
            zero = self.weight * 0.0
            main_out = batch * self.weight
            collab_out = collab * self.weight
            return (
                main_out, zero, 0, torch.zeros(batch.shape[0], 3, dtype=torch.long),
                collab_out, zero, 0, batch, collab, batch, collab,
            )

    def criterion(reconstructed, collab_reconstructed, batch, collab,
                  quant, collab_quant, quantized, collab_quantized):
        recon = (reconstructed - batch).pow(2).mean()
        collab_recon = (collab_reconstructed - collab).pow(2).mean()
        loss = recon + collab_recon + quant + collab_quant
        stats = {
            "recon": float(recon.detach()) + float(collab_recon.detach()),
            "main_mmd": float(recon.detach()),
            "collab_mmd": float(collab_recon.detach()),
            "quant": float((quant + collab_quant).detach()),
            "align": 0.0,
            "total": float(loss.detach()),
        }
        terms = {"recon": recon, "main_mmd": recon, "collab_mmd": collab_recon,
                 "quant": quant, "align": quantized.sum() * 0.0, "total": loss}
        return loss, stats, terms

    loader = [
        (torch.ones(4, 2), torch.ones(4, 2)) for _ in range(3)
    ]
    model = FakeModel()
    optimizer = CountingOptimizer(model.parameters(), lr=0.1)
    scheduler = CountingScheduler()
    _, steps = trainer.train_epoch(
        model, loader, criterion, optimizer, scheduler, torch.device("cpu"),
        epoch_items=12, grad_clip=0.0)
    assert steps == 3
    assert optimizer.step_calls == 3
    assert scheduler.step_calls == 3


def test_codebook_diagnostics_match_an_independent_reference():
    torch.manual_seed(4)
    codebook = torch.randn(8, 4)
    tokens = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    diagnostics = mme_sid.codebook_diagnostics(tokens, [codebook], sigma2=0.5)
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
