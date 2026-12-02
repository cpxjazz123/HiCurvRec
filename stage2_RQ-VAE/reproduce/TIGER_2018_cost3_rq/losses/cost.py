"""CoST contrastive reconstruction with the paper's per-batch candidate set (issue 492).

arXiv 2404.14774 §4.1: the trained batch is partitioned into mutually exclusive
contrast groups of at most 256 items; an input's positive is its own decoder
output, its negatives the other decoder outputs of the same group, and the group
losses are aggregated weighted by their effective item counts. Eq. 4:

L_cl = -log( exp(<x_0, x_hat_0> / tau) / sum_{i in group} exp(<x_0, x_hat_i> / tau) )

tau = 0.1 (paper §4); the weight is COST_WEIGHT in losses/__init__.py.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

COST_TEMPERATURE = 0.1
#: CoST §4.1: the maximum size of one mutually exclusive contrast group.
COST_GROUP_SIZE = 256


def cost_reconstruction_loss(x: torch.Tensor, x_hat: torch.Tensor,
                             temperature: float = COST_TEMPERATURE,
                             group_size: int = COST_GROUP_SIZE) -> torch.Tensor:
    content = F.normalize(x, dim=-1)
    reconstructed = F.normalize(x_hat, dim=-1)
    total = content.shape[0]
    losses = []
    weights = []
    for start in range(0, total, int(group_size)):
        part_c = content[start:start + int(group_size)]
        part_r = reconstructed[start:start + int(group_size)]
        logits = (part_c @ part_r.t()) / float(temperature)
        labels = torch.arange(part_c.shape[0], device=part_c.device)
        losses.append(F.cross_entropy(logits, labels, reduction="sum"))
        weights.append(float(part_c.shape[0]))
    weight = torch.tensor(weights, device=content.device, dtype=torch.float32)
    stacked = torch.stack(losses)
    # Issue 493: the group sums already carry each anchor once; dividing by the
    # total effective item count gives every anchor exactly one vote (weighting
    # the sums by the group sizes again counted items twice).
    return stacked.sum() / weight.sum()
