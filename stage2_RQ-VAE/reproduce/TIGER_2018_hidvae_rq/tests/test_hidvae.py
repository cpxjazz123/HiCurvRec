"""HiD-VAE mechanism tests (Issue #811).

Each test pins one formula from ``reprodce_data/md/20_HiD-VAE.md`` against an
independent reference written directly in the test, or checks the wiring on the
real RQ-VAE path.  The tests intentionally do not import the trainer at module
scope so a formula failure is reported instead of a collection error.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hidvae  # noqa: E402
import hierarchical_tags  # noqa: E402
from model import RQVAE  # noqa: E402


def tiny_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_sizes=(8,),
        codebook_num=3,
        codebook_size=(4, 4, 4),
        codebook_dim=4,
        dropout=0.0,
        beta=0.25,
        vq_type="vq",
        ema_decay=0.99,
        fix_code_embs=False,
        sk_epsilon=0.003,
        sk_iters=2,
    )


def test_constants_match_issue_811():
    assert hidvae.TAU == 0.07
    assert hidvae.BETA_COMMIT == 0.25
    assert hidvae.BETA_SUP == 1.0
    assert hidvae.BETA_UNIQUE == 2.0
    assert hidvae.UNIQUE_MARGIN == 0.9
    assert hidvae.FOCAL_GAMMA == 2.0
    assert hidvae.TAG_LEVEL_SIZES == (32, 128, 512)


def test_reconstruction_is_squared_l2_per_item_mean():
    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    reconstructed = torch.tensor([[0.0, 2.0], [3.0, 1.0]])
    expected = ((target - reconstructed) ** 2).flatten(1).sum(-1).mean()
    assert torch.allclose(hidvae.squared_l2_reconstruction(reconstructed, target), expected)


def test_commitment_sums_layers_and_stops_the_codebook_gradient():
    residuals = [torch.randn(5, 4, requires_grad=True), torch.randn(5, 4, requires_grad=True)]
    codewords = [torch.randn(5, 4, requires_grad=True), torch.randn(5, 4, requires_grad=True)]
    expected = sum(
        (residual - codeword.detach()).pow(2).flatten(1).sum(-1).mean()
        for residual, codeword in zip(residuals, codewords)
    )
    loss = hidvae.commitment_loss(residuals, codewords)
    assert torch.allclose(loss, expected)
    loss.backward()
    assert all(codeword.grad is None for codeword in codewords)
    assert all(residual.grad is not None and residual.grad.abs().sum() > 0 for residual in residuals)


def test_tag_alignment_matches_explicit_cosine_infonce():
    torch.manual_seed(11)
    anchors = torch.randn(6, 4)
    tags = torch.randn(6, 4)
    similarity = F.cosine_similarity(anchors[:, None, :], tags[None, :, :], dim=-1)
    expected = F.cross_entropy(similarity / 0.07, torch.arange(6))
    assert torch.allclose(hidvae.tag_alignment_loss(anchors, tags), expected, atol=1e-6)


def test_focal_loss_matches_gamma_two_reference():
    torch.manual_seed(5)
    logits = torch.randn(7, 4)
    targets = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    log_prob = F.log_softmax(logits, dim=-1)
    picked = log_prob.gather(1, targets[:, None]).squeeze(1)
    probability = picked.exp()
    expected = (-(1.0 - probability).clamp(min=0.0).pow(2.0) * picked).mean()
    assert torch.allclose(hidvae.focal_loss(logits, targets), expected, atol=1e-6)


def test_collision_pairs_and_uniqueness_loss():
    tokens = torch.tensor([
        [1, 2, 3],
        [1, 2, 3],
        [4, 5, 6],
        [1, 2, 3],
        [7, 8, 9],
    ])
    rows, cols = hidvae.collision_pairs(tokens)
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(0, 1), (0, 3), (1, 3)]

    angle = math.radians(15.0)
    z0 = torch.tensor([
        [1.0, 0.0],
        [math.cos(angle), math.sin(angle)],
        [0.0, 1.0],
        [math.cos(angle), -math.sin(angle)],
        [-1.0, 0.0],
    ], requires_grad=True)
    pairs = [(0, 1), (0, 3), (1, 3)]
    cosines = torch.stack([F.cosine_similarity(z0[i], z0[j], dim=0) for i, j in pairs])
    expected = torch.relu(cosines - 0.9).mean()
    loss = hidvae.uniqueness_loss(z0, tokens)
    assert torch.allclose(loss, expected)
    loss.backward()
    assert z0.grad is not None and z0.grad.abs().sum() > 0


def test_uniqueness_loss_is_zero_without_collisions_and_has_no_nan():
    z0 = torch.randn(4, 3, requires_grad=True)
    tokens = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
    loss = hidvae.uniqueness_loss(z0, tokens)
    assert loss.item() == 0.0
    loss.backward()
    assert z0.grad is not None and torch.isfinite(z0.grad).all()


def test_total_loss_uses_the_paper_weights():
    recon = torch.tensor(1.0, requires_grad=True)
    commit = torch.tensor(2.0, requires_grad=True)
    align = torch.tensor(3.0, requires_grad=True)
    pred = torch.tensor(4.0, requires_grad=True)
    unique = torch.tensor(5.0, requires_grad=True)
    expected = 1.0 + 0.25 * 2.0 + 1.0 * (3.0 + 4.0) + 2.0 * 5.0
    total = hidvae.total_loss(recon, commit, align, pred, unique)
    assert torch.allclose(total, torch.tensor(expected))
    total.backward()
    for value, weight in ((commit, 0.25), (align, 1.0), (pred, 1.0), (unique, 2.0)):
        assert math.isclose(float(value.grad), weight)


def test_rq_levels_exposes_cumulative_and_residuals_with_gradients():
    torch.manual_seed(7)
    model = RQVAE(tiny_config(), in_dim=8)
    embeddings = torch.randn(6, 8)
    z0 = model.encoder(embeddings)
    cumulative, tokens, residuals, codewords, unused = hidvae.rq_forward_levels(model.rq, z0)
    assert len(cumulative) == 3 and len(residuals) == 3 and len(codewords) == 3
    assert tokens.shape == (6, 3)
    assert all(value.shape == (6, 4) for value in cumulative)
    assert unused >= 0
    reconstructed = model.decoder(cumulative[-1])
    assert reconstructed.shape == embeddings.shape
    loss = hidvae.squared_l2_reconstruction(reconstructed, embeddings)
    loss = loss + hidvae.commitment_loss(residuals, codewords)
    loss.backward()
    assert model.encoder.mlp[1].weight.grad is not None
    assert model.decoder.mlp[-1].weight.grad is not None


def test_hierarchical_tags_are_nested_deterministic_and_have_centroids():
    torch.manual_seed(3)
    centres = torch.tensor([
        [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
        [5.0, 5.0], [5.0, 5.0], [5.0, 5.0],
        [10.0, 0.0], [10.0, 0.0], [10.0, 0.0],
        [0.0, 10.0], [0.0, 10.0], [0.0, 10.0],
    ])
    embeddings = centres + 0.01 * torch.randn(12, 2)
    first = hierarchical_tags.build_hierarchical_tags(
        embeddings.numpy(), level_sizes=(2, 4, 8), subclusters=2, seed=42)
    second = hierarchical_tags.build_hierarchical_tags(
        embeddings.numpy(), level_sizes=(2, 4, 8), subclusters=2, seed=42)
    assert (first["labels"] == second["labels"]).all()
    labels = first["labels"]
    assert labels.shape == (12, 3)
    assert labels[:, 0].max() < 2 and labels[:, 1].max() < 4 and labels[:, 2].max() < 8
    for coarse in sorted(set(labels[:, 0].tolist())):
        mask = labels[:, 0] == coarse
        assert len(set(labels[mask, 1].tolist())) <= 2
    for medium in sorted(set(labels[:, 1].tolist())):
        mask = labels[:, 1] == medium
        assert len(set(labels[mask, 2].tolist())) <= 2
    assert [centroid.shape for centroid in first["centroids"]] == [(2, 2), (4, 2), (8, 2)]
    assert first["metadata"]["sklearn_version"] == hierarchical_tags.sklearn.__version__


def test_sid_export_and_reload_have_zero_differences(tmp_path):
    import train_rqvae as trainer

    torch.manual_seed(9)
    model = RQVAE(tiny_config(), in_dim=8)
    embeddings = torch.randn(12, 8)
    with torch.no_grad():
        model.init_codebook(embeddings)
    checkpoint = tmp_path / "ckpt.pth"
    output_sid = tmp_path / "sids.npy"
    output_json = tmp_path / "sids.json"
    raw, sid, _ = trainer.save_final_checkpoint_and_export(
        model, embeddings, checkpoint, output_sid, output_json,
        [4, 4, 4], 0.0, 1, 42)
    assert sid.shape == (12, 4)
    assert len({tuple(row) for row in sid.tolist()}) == 12
    reloaded = RQVAE(tiny_config(), in_dim=8)
    payload = torch.load(checkpoint, map_location="cpu")
    reloaded.load_state_dict(payload["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        restored = reloaded.get_indices(embeddings).numpy()
    assert (restored != raw).sum() == 0


def test_stack_total_loss_reaches_every_trainable_head():
    torch.manual_seed(23)
    config = tiny_config()
    stack = hidvae.HiDVAEStack(config, in_dim=8, tag_dim=8, level_sizes=(4, 4, 4))
    embeddings = torch.randn(6, 8)
    labels = torch.randint(0, 4, (6, 3))
    centroids = [torch.randn(4, 8) for _ in range(3)]
    outputs = stack(embeddings, labels, centroids)
    assert torch.isfinite(outputs["total"])
    outputs["total"].backward()
    assert stack.tokenizer.encoder.mlp[1].weight.grad.abs().sum() > 0
    assert stack.tokenizer.decoder.mlp[-1].weight.grad.abs().sum() > 0
    assert stack.tokenizer.rq.vq_layers[0].embed.weight.grad.abs().sum() > 0
    assert stack.projectors[0].projection.weight.grad.abs().sum() > 0
    assert stack.classifiers[0].network[0].weight.grad.abs().sum() > 0


def test_tag_cache_round_trip(tmp_path):
    torch.manual_seed(31)
    embeddings = torch.randn(20, 4).numpy()
    built = hierarchical_tags.build_hierarchical_tags(
        embeddings, level_sizes=(2, 4, 8), subclusters=2, seed=42)
    cache = tmp_path / "tags.npz"
    hierarchical_tags.save_cache(cache, built)
    loaded = hierarchical_tags.load_cache(cache)
    assert (loaded["labels"] == built["labels"]).all()
    assert len(loaded["centroids"]) == 3
    assert all(
        torch.allclose(torch.from_numpy(a), torch.from_numpy(b))
        for a, b in zip(loaded["centroids"], built["centroids"])
    )
    assert loaded["metadata"]["seed"] == 42


def test_codebook_loss_matches_reference_and_trains_only_the_codeword():
    residuals = [torch.randn(5, 4, requires_grad=True)]
    codewords = [torch.randn(5, 4, requires_grad=True)]
    expected = (residuals[0].detach() - codewords[0]).pow(2).flatten(1).sum(-1).mean()
    loss = hidvae.codebook_loss(residuals, codewords)
    assert torch.allclose(loss, expected)
    loss.backward()
    assert codewords[0].grad is not None and codewords[0].grad.abs().sum() > 0
    assert residuals[0].grad is None


# --------------------------------------------------------------------------- #
# Issue #817: paper-native optimisation frequency, parameter coupling, and
# short-run dynamics diagnostics.
# --------------------------------------------------------------------------- #
def test_trainer_uses_the_paper_batch_and_learning_rate():
    import train_rqvae as trainer

    assert trainer.BATCH_SIZE_PER_RANK == 128
    assert trainer.LR == 3e-4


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

    class FakeStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, batch, labels, tag_centroids):
            total = self.weight.pow(2) * batch.sum()
            zero = total * 0.0
            return {
                "total": total,
                "recon": total,
                "commit": zero,
                "codebook": zero,
                "align": zero,
                "pred": zero,
                "unique": zero,
                "tokens": torch.zeros(batch.shape[0], 3, dtype=torch.long),
                "unused": 0,
                "collision": 0.0,
            }

    loader = [
        (torch.ones(4, 2), torch.zeros(4, 3, dtype=torch.long))
        for _ in range(3)
    ]
    model = FakeStack()
    optimizer = CountingOptimizer(model.parameters(), lr=0.1)
    scheduler = CountingScheduler()
    _, _, _, steps = trainer.train_epoch(
        model, loader, optimizer, scheduler, torch.device("cpu"),
        tag_centroids=[], epoch_items=12, grad_clip=0.0)
    assert steps == 3
    assert optimizer.step_calls == 3
    assert scheduler.step_calls == 3


def test_codebook_diagnostics_match_an_independent_reference():
    torch.manual_seed(4)
    codebook = torch.randn(8, 4)
    tokens = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    diagnostics = hidvae.codebook_diagnostics(tokens, [codebook], sigma2=0.5)
    level = diagnostics["levels"][0]

    counts = torch.bincount(tokens[:, 0], minlength=codebook.shape[0]).double()
    prior = counts / counts.sum()
    centers = codebook.double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    overlap = (prior[:, None] * prior[None, :]
               * torch.exp(-distances / (4.0 * 0.5))).sum()
    entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()

    assert level["used_codes"] == 5
    assert math.isclose(level["O_pi"], float(overlap), rel_tol=1e-9)
    assert math.isclose(level["K_eff"], float(1.0 / overlap), rel_tol=1e-9)
    assert math.isclose(level["perplexity"], float(entropy.exp()), rel_tol=1e-9)
