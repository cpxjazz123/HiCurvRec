"""Issue #398: DRQ-VAE+CL - continuous-latent InfoNCE (paper Eq. 2, lambda = 0.3).

Positives are adjacent item transitions of the frozen training split (co-occurrence);
negatives are the other items of the in-batch pool. The similarity is the cosine of the
unquantised latent, temperature 0.07 (the historical contrastive value), and each row
masks itself and its known positive.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

LAMBDA_CL = 0.3
TEMPERATURE = 0.07
PAIR_BATCH = 2048


def transition_pairs(train_frame) -> np.ndarray:
    """Adjacent (history[-1], target) pairs over the training interactions."""
    pairs: list[tuple[int, int]] = []
    for history, target in zip(
        train_frame["seen_history"].to_numpy(),
        train_frame["target"].to_numpy(dtype=np.int64),
    ):
        if history is None or len(history) == 0:
            continue
        pairs.append((int(history[-1]), int(target)))
    if not pairs:
        raise ValueError("Training parquet contains no history-target pairs")
    return np.asarray(pairs, dtype=np.int64)


def info_nce(z_src: torch.Tensor, z_tgt: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:
    """Symmetric InfoNCE over one batch; self and the known positive are masked."""
    z_src = F.normalize(z_src, dim=-1)
    z_tgt = F.normalize(z_tgt, dim=-1)
    logits = z_src @ z_tgt.t() / temperature
    n = logits.shape[0]
    targets = torch.arange(n, device=logits.device)
    logits[targets, targets] = -1e4
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))
