"""DRQ-VAE+CL mechanism (arXiv:2606.01844v1).

Stage 1 is the continuous VAE from DRQ-VAE, plus the paper's optional
behavior-aware InfoNCE term with the fixed weight ``lambda = 0.3``.  Positive
pairs come only from the frozen training split: ``seen_history[-1] -> target``.
The RQ stack is never called during Stage 1; Stage 2 reuses DRQ's offline
residual K-Means and reports the paper's Eq. (1) diagnostics.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from drqk import overlap_rate

LAMBDA = 0.3
TEMPERATURE = 0.1


def build_positive_pairs(train_frame: pd.DataFrame) -> list[tuple[int, int]]:
    """Train-only adjacent co-occurrence pairs: ``history[-1] -> target``.

    The caller must pass the frozen training parquet.  No validation/test frame
    is accepted by this API, and rows without a history or with a self-pair are
    skipped.
    """
    pairs: list[tuple[int, int]] = []
    for history, target in zip(
        train_frame["seen_history"].to_numpy(),
        train_frame["target"].to_numpy(dtype=np.int64),
    ):
        if history is None or len(history) == 0:
            continue
        anchor = int(history[-1])
        positive = int(target)
        if anchor == positive:
            continue
        pairs.append((anchor, positive))
    if not pairs:
        raise ValueError("training parquet produced no positive pairs")
    return pairs


def positive_map(pairs: Iterable[tuple[int, int]]) -> dict[int, set[int]]:
    mapping: dict[int, set[int]] = defaultdict(set)
    for anchor, positive in pairs:
        mapping[int(anchor)].add(int(positive))
    return dict(mapping)


def build_known_matrix(
    num_items: int,
    pairs: Iterable[tuple[int, int]],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Dense ``anchor -> positive`` membership table for the training pairs.

    The table is built on CPU and moved once; the training loop then gathers a
    batch-sized mask with a single advanced-index operation.  The previous
    implementation asked the GPU for every ``(row, col)`` element, which turned
    a 4096-pair batch into 16.7M device synchronisations.
    """
    matrix = torch.zeros((int(num_items), int(num_items)), dtype=torch.bool)
    for anchor, positive in pairs:
        matrix[int(anchor), int(positive)] = True
    return matrix if device is None else matrix.to(device)


def build_known_mask(
    anchor_ids: torch.Tensor,
    positive_ids: torch.Tensor,
    known_positives: dict[int, set[int]],
    known_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boolean ``(batch, batch)`` mask: column is a known positive of the row."""
    if known_matrix is not None:
        matrix = known_matrix
        if matrix.device != anchor_ids.device:
            matrix = matrix.to(anchor_ids.device)
        return matrix[anchor_ids][:, positive_ids]
    anchor_cpu = anchor_ids.detach().cpu().tolist()
    positive_cpu = positive_ids.detach().cpu().tolist()
    rows = []
    for anchor in anchor_cpu:
        positives = known_positives.get(int(anchor), set())
        rows.append([int(positive) in positives for positive in positive_cpu])
    return torch.tensor(rows, dtype=torch.bool, device=anchor_ids.device)


def info_nce(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    anchor_ids: torch.Tensor,
    positive_ids: torch.Tensor,
    known_positives: dict[int, set[int]],
    temperature: float = TEMPERATURE,
    known_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-batch InfoNCE with diagonal positives and known-positive masking.

    ``anchor``/``positive`` are the continuous encoder outputs.  The diagonal is
    the supervised positive.  Any other key that is a known positive of the
    anchor (from the training pair table) or the anchor itself is masked out, so
    it cannot be treated as a negative.
    """
    if anchor.shape != positive.shape or anchor.dim() != 2:
        raise ValueError("anchor and positive must be matching (batch, dim) tensors")
    if anchor.shape[0] < 2:
        raise ValueError("InfoNCE needs at least two pairs")
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    logits = anchor @ positive.t() / float(temperature)
    batch = anchor.shape[0]
    eye = torch.eye(batch, dtype=torch.bool, device=anchor.device)
    known = build_known_mask(anchor_ids, positive_ids, known_positives, known_matrix)
    self_mask = anchor_ids[:, None].eq(positive_ids[None, :])
    mask = (known | self_mask) & ~eye
    logits = logits.masked_fill(mask, -1.0e9)
    labels = torch.arange(batch, device=anchor.device)
    return F.cross_entropy(logits, labels)


def codebook_diagnostics(
    model,
    embeddings: torch.Tensor,
    sigma2: float | None = None,
) -> dict:
    """Compute Eq. (1) ``O_pi`` and ``K_eff = 1/O_pi`` on the fitted codebooks.

    The paper's experiment section fixes the perturbation to
    ``sigma2 = 1.0 * Var(Z)``; the default therefore uses the per-level
    residual variance (trace of the covariance over the latent dimension) and
    records it explicitly.  Priors are the empirical assignment frequencies.
    Passing a number keeps the fixed-variance form for comparisons.
    """
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    with torch.no_grad():
        residual = model.encoder(embeddings)
        levels = []
        for level, layer in enumerate(model.rq.vq_layers):
            level_sigma2 = (float(residual.var(dim=0, unbiased=False).mean())
                            if sigma2 is None else float(sigma2))
            distances = layer._distances(residual)
            indices = torch.argmin(distances, dim=-1)
            counts = torch.bincount(indices, minlength=layer.n_embed).double()
            prior = counts / counts.sum()
            entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
            overlap = overlap_rate(layer.embed.weight, prior, level_sigma2)
            levels.append({
                "level": level,
                "used_codes": int((counts > 0).sum()),
                "perplexity": float(entropy.exp()),
                "O_pi": float(overlap),
                "K_eff": float(1.0 / overlap),
                "sigma2": level_sigma2,
            })
            residual = residual - layer.embed.weight[indices]
    recorded = ("per-level residual variance" if sigma2 is None else float(sigma2))
    return {"levels": levels, "sigma2": recorded}
