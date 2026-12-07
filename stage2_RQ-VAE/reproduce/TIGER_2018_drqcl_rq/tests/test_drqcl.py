"""DRQ-VAE+CL mechanism tests: continuous Stage 1 and offline Stage 2."""
from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import drqcl  # noqa: E402
import drqk  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402


def make_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_sizes=(8,),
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


def test_squared_l2_reconstruction_matches_formula():
    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    reconstructed = torch.tensor([[0.0, 2.0], [3.0, 1.0]])
    expected = ((target - reconstructed) ** 2).flatten(1).sum(-1).mean()
    assert torch.allclose(trainer.continuous_reconstruction_loss(reconstructed, target), expected)


def test_lambda_is_fixed_to_point_three():
    assert drqcl.LAMBDA == 0.3
    assert drqcl.TEMPERATURE == 0.1


def test_positive_pairs_use_last_history_item_and_target():
    frame = pd.DataFrame({
        "seen_history": [[1, 2], [3], [4, 5], None],
        "target": [2, 4, 5, 6],
    })
    pairs = drqcl.build_positive_pairs(frame)
    assert pairs == [(2, 2), (3, 4)] or pairs == [(3, 4)]
    # A self pair is not a contrastive positive.
    assert (2, 2) not in pairs
    assert (3, 4) in pairs


def test_known_matrix_mask_matches_reference():
    anchor_ids = torch.tensor([0, 1, 2, 3])
    positive_ids = torch.tensor([4, 5, 6, 7])
    known = {0: {4, 6}, 1: {5}, 2: set(), 3: {7}}
    matrix = drqcl.build_known_matrix(
        8, [(anchor, positive) for anchor, positives in known.items() for positive in positives]
    )
    got = drqcl.build_known_mask(anchor_ids, positive_ids, known, known_matrix=matrix)
    expected = torch.tensor([
        [True, False, True, False],
        [False, True, False, False],
        [False, False, False, False],
        [False, False, False, True],
    ])
    assert torch.equal(got, expected)


def test_info_nce_dense_matrix_matches_dict():
    torch.manual_seed(19)
    anchor = torch.randn(5, 6)
    positive = torch.randn(5, 6)
    anchor_ids = torch.tensor([0, 1, 2, 3, 4])
    positive_ids = torch.tensor([5, 6, 7, 8, 9])
    known = {0: {5, 7}, 1: {6}, 2: set(), 3: {8}, 4: {9}}
    pairs = [(a, p) for a, ps in known.items() for p in ps]
    matrix = drqcl.build_known_matrix(10, pairs)
    dense = drqcl.info_nce(anchor, positive, anchor_ids, positive_ids, known,
                           known_matrix=matrix)
    fallback = drqcl.info_nce(anchor, positive, anchor_ids, positive_ids, known)
    assert torch.allclose(dense, fallback, atol=1e-7, rtol=0)


def test_info_nce_masks_self_and_known_positives():
    torch.manual_seed(7)
    anchor = torch.randn(3, 4, requires_grad=True)
    positive = torch.randn(3, 4, requires_grad=True)
    anchor_ids = torch.tensor([10, 11, 12])
    positive_ids = torch.tensor([20, 21, 22])
    known = {10: {20, 21}, 11: {21}, 12: {22}}
    got = drqcl.info_nce(anchor, positive, anchor_ids, positive_ids, known)
    expected_logits = F.normalize(anchor, dim=-1) @ F.normalize(positive, dim=-1).t() / 0.1
    mask = torch.tensor([
        [False, True, False],   # 21 is also a known positive of 10
        [False, False, False],  # diagonal 21
        [False, False, False],
    ])
    expected = F.cross_entropy(expected_logits.masked_fill(mask, -1e9), torch.arange(3))
    assert torch.allclose(got, expected, atol=1e-7, rtol=0)
    got.backward()
    assert anchor.grad is not None and positive.grad is not None


def test_stage1_leaves_rq_parameters_untouched():
    torch.manual_seed(11)
    model = RQVAE(make_config(), in_dim=10)
    model.init_codebook(torch.randn(20, 10))
    model.train()
    before = {name: parameter.detach().clone()
              for name, parameter in model.rq.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    embeddings = torch.randn(16, 10)
    reconstructed, z = model(embeddings, continuous=True)
    recon = trainer.continuous_reconstruction_loss(reconstructed, embeddings)
    contrastive = drqcl.info_nce(
        z[:8], z[8:], torch.arange(8), torch.arange(8, 16),
        {i: {i + 8} for i in range(8)},
    )
    (recon + drqcl.LAMBDA * contrastive).backward()
    optimizer.step()
    for name, parameter in model.rq.named_parameters():
        assert torch.equal(parameter.detach(), before[name]), name
        assert parameter.grad is None or torch.count_nonzero(parameter.grad) == 0, name


def test_overlap_and_effective_codebook_diagnostics():
    torch.manual_seed(13)
    codebook = torch.randn(8, 4)
    prior = torch.softmax(torch.randn(8), dim=0)
    sigma2 = 0.5
    dist2 = (codebook[:, None] - codebook[None, :]).pow(2).sum(-1)
    expected = (prior[:, None] * prior[None, :] *
                torch.exp(-dist2 / (4.0 * sigma2))).sum().double()
    got = drqk.overlap_rate(codebook, prior, sigma2)
    assert torch.allclose(got, expected, atol=1e-8)
    assert torch.allclose(drqk.effective_codebook_size(codebook, prior, sigma2),
                          expected.reciprocal(), atol=1e-8)


def test_residual_kmeans_refit_and_checkpoint_reload():
    torch.manual_seed(17)
    model = RQVAE(make_config(), in_dim=10)
    embeddings = torch.randn(20, 10)
    model.init_codebook(embeddings)
    model.eval()
    report = drqk.residual_kmeans_refit(model, embeddings, seed=42)
    diagnostics = drqcl.codebook_diagnostics(model, embeddings)
    assert len(report["levels"]) == 3
    assert len(diagnostics["levels"]) == 3
    assert all(level["K_eff"] > 0 for level in diagnostics["levels"])
    before = model.get_indices(embeddings)

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = RQVAE(make_config(), in_dim=10)
    restored.load_state_dict(torch.load(buffer, map_location="cpu"))
    restored.eval()
    after = restored.get_indices(embeddings)
    assert torch.equal(before, after)
