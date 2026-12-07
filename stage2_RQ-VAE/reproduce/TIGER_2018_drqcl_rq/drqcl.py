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
SIGMA2 = 1.0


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


def info_nce(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    anchor_ids: torch.Tensor,
    positive_ids: torch.Tensor,
    known_positives: dict[int, set[int]],
    temperature: float = TEMPERATURE,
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
    known = torch.zeros((batch, batch), dtype=torch.bool, device=anchor.device)
    for row in range(batch):
        positives = known_positives.get(int(anchor_ids[row].item()), set())
        for col in range(batch):
            if int(positive_ids[col].item()) in positives:
                known[row, col] = True
    self_mask = anchor_ids[:, None].eq(positive_ids[None, :])
    mask = (known | self_mask) & ~eye
    logits = logits.masked_fill(mask, -1.0e9)
    labels = torch.arange(batch, device=anchor.device)
    return F.cross_entropy(logits, labels)


def codebook_diagnostics(
    model,
    embeddings: torch.Tensor,
    sigma2: float = SIGMA2,
) -> dict:
    """Compute Eq. (1) ``O_pi`` and ``K_eff = 1/O_pi`` on the fitted codebooks.

    The paper does not state the perturbation variance used in the reported
    diagnostics; the frozen implementation uses ``sigma2 = 1.0`` and records it
    explicitly.  Priors are the empirical assignment frequencies.
    """
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    with torch.no_grad():
        residual = model.encoder(embeddings)
        levels = []
        for level, layer in enumerate(model.rq.vq_layers):
            distances = layer._distances(residual)
            indices = torch.argmin(distances, dim=-1)
            counts = torch.bincount(indices, minlength=layer.n_embed).double()
            prior = counts / counts.sum()
            overlap = overlap_rate(layer.embed.weight, prior, sigma2)
            levels.append({
                "level": level,
                "used_codes": int((counts > 0).sum()),
                "O_pi": float(overlap),
                "K_eff": float(1.0 / overlap),
                "sigma2": float(sigma2),
            })
            residual = residual - layer.embed.weight[indices]
    return {"levels": levels, "sigma2": float(sigma2)}
