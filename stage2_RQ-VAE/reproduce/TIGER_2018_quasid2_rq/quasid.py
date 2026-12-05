"""Issue #419: QuaSID (paper arxiv 2603.00632 section 4) inside the RQ-VAE.

- Collaborative dual-tower contrastive alignment on Swing-style trigger/target pairs from the
  frozen training split (normalized encoder embeddings, scaled batch similarities, diagonal
  positives).  The InfoNCE denominator masks same-trigger false negatives exactly as the
  paper's M_{m,n}: column n is excluded for row m when n != m and the two pairs share the
  trigger item id.
- CVPM: the valid-pair mask M masks the same item and the constructed positive pairs.
- HaMR: mask-conditioned hinge margins on the cosine distance, partitioned by the SID Hamming
  distance: full collisions (H=0) and partial collisions (0<H<=R).

The constants are recorded here and bound to the paper's section 5.6 sensitivity setup; the
loss structure follows equations (6)-(11) of the paper.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TEMPERATURE = 0.1
LAMBDA_CL = 0.1
LAMBDA_FULL = 1.0
LAMBDA_PARTIAL = 0.5
MARGIN_FULL = 0.5
MARGIN_PARTIAL = 0.3
HAMMING_RADIUS = 1
PAIR_BATCH = 2048


def swing_pairs(train_frame) -> np.ndarray:
    """Co-engagement (trigger, target) pairs from the training histories, deduplicated."""
    seen = set()
    pairs = []
    for history in train_frame["seen_history"].to_numpy():
        if history is None or len(history) < 2:
            continue
        items = [int(x) for x in history]
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                key = (items[a], items[b])
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
    return np.asarray(pairs, dtype=np.int64)


def dual_tower_loss(z: torch.Tensor, trigger: torch.Tensor, target: torch.Tensor,
                    trigger_ids: torch.Tensor | None = None) -> torch.Tensor:
    e = F.normalize(z, dim=-1)
    sim = e[trigger] @ e[target].t() / TEMPERATURE
    labels = torch.arange(sim.shape[0], device=sim.device)
    if trigger_ids is not None:
        # Paper L_cl: M_{m,n}=0 for n != m when id(e_t^n)=id(e_t^m), i.e. a
        # repeated trigger item is a false negative for every other column.
        same = trigger_ids[:, None].eq(trigger_ids[None, :])
        same = same & ~torch.eye(same.shape[0], dtype=torch.bool, device=same.device)
        sim = sim.masked_fill(same, float("-inf"))
    return F.cross_entropy(sim, labels)


def cvpm_mask(item_ids: torch.Tensor, positive_pairs: torch.Tensor) -> torch.Tensor:
    """Mask the same item's every position and the constructed (bidirectional) positives."""
    n = item_ids.numel()
    mask = torch.ones(n, n, device=item_ids.device)
    mask.fill_diagonal_(0.0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    mask[same] = 0.0
    rows = positive_pairs[:, 0]
    cols = positive_pairs[:, 1]
    mask[rows, cols] = 0.0
    mask[cols, rows] = 0.0
    return mask


def hamr_loss(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
              positive_pairs: torch.Tensor) -> torch.Tensor:
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = cvpm_mask(item_ids, positive_pairs)
    full = ((hamming == 0) & (mask > 0)).float()
    partial = ((hamming > 0) & (hamming <= HAMMING_RADIUS) & (mask > 0)).float()
    loss_full = (full * F.relu(MARGIN_FULL - dist)).sum() / full.sum().clamp_min(1)
    loss_partial = (partial * F.relu(MARGIN_PARTIAL - dist)).sum() / partial.sum().clamp_min(1)
    return LAMBDA_FULL * loss_full + LAMBDA_PARTIAL * loss_partial
