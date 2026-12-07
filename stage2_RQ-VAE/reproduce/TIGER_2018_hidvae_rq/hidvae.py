"""HiD-VAE mechanism (arXiv:2508.04618v2).

Paper: hierarchical tag alignment + tag prediction on the cumulative RQ-VAE
representation, plus a uniqueness penalty on the pre-quantization latent for
items whose full discrete ID collides inside the batch.

The paper has no usable official repository (SOURCES.md records HTTP 410), so
every loss below is implemented from ``reprodce_data/md/20_HiD-VAE.md`` and the
tests compare it with an independent reference written in the test file.

Adaptation recorded in the alignment evidence:
  * the Amazon-2018 item table has no category column, so the L=3 hierarchy is
    built deterministically from ``sentence_t5.npy`` by nested K-Means
    (32 / 128 / 512 classes, seed 42); level tag embeddings are the class
    centroids in the same 768-d sentence space;
  * the paper's batch size for Stage 1 is 128 with an LR of 3e-4, while the
    frozen project protocol fixes per-rank 4096 / LR 1e-3; the frozen protocol
    wins and the deviation is recorded;
  * the commitment term is the sum over layers of the RQ-VAE residual
    commitment, matching the paper's "summed over all L quantization stages".
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # the candidate tree keeps the frozen baseline's model package
    from model import RQVAE
except Exception:  # pragma: no cover - only for isolated imports
    RQVAE = None  # type: ignore[assignment]

TAU = 0.07
BETA_COMMIT = 0.25
BETA_SUP = 1.0
BETA_UNIQUE = 2.0
UNIQUE_MARGIN = 0.9
FOCAL_GAMMA = 2.0

TAG_LEVEL_SIZES = (32, 128, 512)
TAG_SUBCLUSTERS = 4
TAG_SEED = 42


# --------------------------------------------------------------------------- #
# Paper losses
# --------------------------------------------------------------------------- #
def squared_l2_reconstruction(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L_recon = ||x - x_hat||_2^2, averaged over the batch.

    The paper writes the squared vector norm, not an element-wise MSE; the
    per-item sum over feature dimensions is therefore kept.
    """
    squared = (reconstructed - target).pow(2)
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def codebook_loss(
    residuals: Iterable[torch.Tensor], codewords: Iterable[torch.Tensor]
) -> torch.Tensor:
    """Standard RQ-VAE codebook term sum_l ||sg[r_{l-1}] - e^(l)||_2^2.

    The paper's Eq. (8) spells out the encoder commitment only, but its RQ-VAE
    backbone still has to learn the codewords.  This is the frozen baseline's
    quantization term: the selected codeword is pulled towards the (detached)
    residual, while L_commit pulls the encoder towards the codeword.
    """
    terms = [
        (residual.detach() - codeword).pow(2).flatten(1).sum(dim=-1).mean()
        for residual, codeword in zip(residuals, codewords)
    ]
    if not terms:
        raise ValueError("codebook_loss needs at least one quantization level")
    return torch.stack(terms).sum()


def commitment_loss(
    residuals: Iterable[torch.Tensor], codewords: Iterable[torch.Tensor]
) -> torch.Tensor:
    """L_commit = sum_l ||r_{l-1} - sg[e^(l)]||_2^2.

    ``stop_gradient`` on the selected codeword is load-bearing: the encoder is
    pulled towards the codebook, the codebook is not pulled by this term.
    """
    terms = [
        (residual - codeword.detach()).pow(2).flatten(1).sum(dim=-1).mean()
        for residual, codeword in zip(residuals, codewords)
    ]
    if not terms:
        raise ValueError("commitment_loss needs at least one quantization level")
    return torch.stack(terms).sum()


def tag_alignment_loss(
    anchors: torch.Tensor,
    target_embeddings: torch.Tensor,
    temperature: float = TAU,
) -> torch.Tensor:
    """Eq. (3): batch InfoNCE on cosine similarity / tau, diagonal positives."""
    if anchors.shape[0] != target_embeddings.shape[0]:
        raise ValueError("tag alignment needs one target embedding per anchor")
    anchor = F.normalize(anchors, dim=-1)
    target = F.normalize(target_embeddings, dim=-1)
    logits = anchor @ target.t() / float(temperature)
    labels = torch.arange(anchors.shape[0], device=anchors.device)
    return F.cross_entropy(logits, labels)


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = FOCAL_GAMMA,
) -> torch.Tensor:
    """Multi-class focal loss, -alpha_t (1-p_t)^gamma log p_t with alpha_t=1."""
    log_probability = F.log_softmax(logits, dim=-1)
    picked = log_probability.gather(1, targets[:, None]).squeeze(1)
    probability = picked.exp()
    return (-(1.0 - probability).clamp(min=0.0).pow(float(gamma)) * picked).mean()


def collision_pairs(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows (i, j), i < j, whose full discrete ID tuples are identical."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for row, values in enumerate(tokens.detach().to("cpu").tolist()):
        groups.setdefault(tuple(int(value) for value in values), []).append(row)
    left: list[int] = []
    right: list[int] = []
    for rows in groups.values():
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                left.append(rows[a])
                right.append(rows[b])
    return (
        torch.tensor(left, dtype=torch.long, device=tokens.device),
        torch.tensor(right, dtype=torch.long, device=tokens.device),
    )


def uniqueness_loss(
    z0: torch.Tensor,
    tokens: torch.Tensor,
    margin: float = UNIQUE_MARGIN,
) -> torch.Tensor:
    """Eq. (5): mean relu(cos(z0_i, z0_j) - m) over colliding ID pairs.

    The discrete rows are only used to select pairs; no gradient flows through
    the argmin.  |P| = 0 returns a graph-connected zero (no NaN, valid backward).
    """
    left, right = collision_pairs(tokens)
    if left.numel() == 0:
        return z0.sum() * 0.0
    normalized = F.normalize(z0, dim=-1)
    cosine = (normalized[left] * normalized[right]).sum(dim=-1)
    return torch.relu(cosine - float(margin)).mean()


def total_loss(
    recon: torch.Tensor,
    commit: torch.Tensor,
    align: torch.Tensor,
    pred: torch.Tensor,
    unique: torch.Tensor,
) -> torch.Tensor:
    """Eq. (8): recon + b_commit*commit + b_sup*(align+pred) + b_unique*unique."""
    return (
        recon
        + BETA_COMMIT * commit
        + BETA_SUP * (align + pred)
        + BETA_UNIQUE * unique
    )


# --------------------------------------------------------------------------- #
# Real RQ-VAE path
# --------------------------------------------------------------------------- #
def rq_forward_levels(rq, z0: torch.Tensor):
    """Run the frozen RQ stack and expose per-level cumulative representations.

    Returns ``(cumulative, tokens, residuals, codewords, unused_total)`` where
    ``cumulative[l]`` is z_q^(l) with the RQ-VAE straight-through path and
    ``residuals[l]`` is r_{l-1}, i.e. exactly the tensors the paper's losses
    consume.  ``codewords[l]`` is e^(l) (detached only inside L_commit).
    """
    cumulative: list[torch.Tensor] = []
    tokens: list[torch.Tensor] = []
    residuals: list[torch.Tensor] = []
    codewords: list[torch.Tensor] = []
    residual = z0
    running = torch.zeros_like(z0)
    unused_total = 0.0
    for layer in rq.vq_layers:
        quant, _quant_loss, unused, indices = layer(residual)
        codeword = layer.embed_code(indices).view_as(residual)
        residuals.append(residual)
        codewords.append(codeword)
        running = running + quant
        cumulative.append(running)
        tokens.append(indices)
        residual = residual - quant
        unused_total += float(unused)
    return (
        cumulative,
        torch.stack(tokens, dim=1),
        residuals,
        codewords,
        int(unused_total),
    )


def collision_rate(tokens: torch.Tensor) -> float:
    """Diagnostic: 1 - distinct three-code rows / rows (Stage3 gate metric)."""
    rows = tokens.detach().to("cpu").numpy()
    return float(1.0 - len({tuple(row) for row in rows.tolist()}) / len(rows))


# --------------------------------------------------------------------------- #
# Supervision heads
# --------------------------------------------------------------------------- #
class TagProjector(nn.Module):
    """P_l: project the level-l tag embedding into the quantized latent space."""

    def __init__(self, tag_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(int(tag_dim), int(latent_dim))

    def forward(self, tag_embeddings: torch.Tensor) -> torch.Tensor:
        return self.projection(tag_embeddings)


class TagClassifier(nn.Module):
    """C_l: deeper levels get a wider hidden layer and higher dropout."""

    def __init__(self, latent_dim: int, num_classes: int, level: int) -> None:
        super().__init__()
        hidden = 2 * int(latent_dim) * int(level)
        dropout = 0.1 * int(level)
        self.network = nn.Sequential(
            nn.Linear(int(latent_dim), hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, int(num_classes)),
        )

    def forward(self, quantized: torch.Tensor) -> torch.Tensor:
        return self.network(quantized)


def build_supervision(
    tag_dim: int, latent_dim: int, level_sizes: Iterable[int]
) -> tuple[nn.ModuleList, nn.ModuleList]:
    sizes = tuple(int(size) for size in level_sizes)
    projectors = nn.ModuleList(
        TagProjector(tag_dim, latent_dim) for _ in sizes
    )
    classifiers = nn.ModuleList(
        TagClassifier(latent_dim, size, level=level + 1)
        for level, size in enumerate(sizes)
    )
    return projectors, classifiers


class HiDVAEStack(nn.Module):
    """RQ-VAE tokenizer plus the per-level projectors and classifiers."""

    def __init__(
        self,
        config,
        *,
        in_dim: int,
        tag_dim: int,
        level_sizes: Iterable[int] = TAG_LEVEL_SIZES,
    ) -> None:
        super().__init__()
        if RQVAE is None:  # pragma: no cover - import guard
            raise ImportError("model.RQVAE is required for HiDVAEStack")
        self.tokenizer = RQVAE(config, in_dim=in_dim)
        self.level_sizes = tuple(int(size) for size in level_sizes)
        self.projectors, self.classifiers = build_supervision(
            tag_dim, int(config.codebook_dim), self.level_sizes
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        tag_centroids: list[torch.Tensor],
    ) -> dict[str, torch.Tensor | int]:
        z0 = self.tokenizer.encoder(embeddings)
        cumulative, tokens, residuals, codewords, unused = rq_forward_levels(
            self.tokenizer.rq, z0
        )
        reconstructed = self.tokenizer.decoder(cumulative[-1])
        recon = squared_l2_reconstruction(reconstructed, embeddings)
        commit = commitment_loss(residuals, codewords)
        codebook = codebook_loss(residuals, codewords)
        align = embeddings.new_zeros(())
        pred = embeddings.new_zeros(())
        for level, quantized in enumerate(cumulative):
            level_labels = labels[:, level]
            projected = self.projectors[level](tag_centroids[level][level_labels])
            align = align + tag_alignment_loss(quantized, projected)
            pred = pred + focal_loss(self.classifiers[level](quantized), level_labels)
        unique = uniqueness_loss(z0, tokens)
        total = total_loss(recon, commit, align, pred, unique) + codebook
        return {
            "total": total,
            "recon": recon,
            "commit": commit,
            "codebook": codebook,
            "align": align,
            "pred": pred,
            "unique": unique,
            "tokens": tokens,
            "unused": unused,
            "collision": collision_rate(tokens),
        }
