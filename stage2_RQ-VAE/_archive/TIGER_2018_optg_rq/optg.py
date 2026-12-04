"""Issue #354 group 4 (OptG-style): decoupling regulariser between the per-level codebook embeddings."""
from __future__ import annotations

import numpy as np
import torch

COEFF = 0.05
BATCH_PER_RANK = 256
SEED = 42


def _codebook(rq, level: int) -> torch.Tensor:
    return rq.vq_layers[level].embed.weight


class OptGAux:
    """Penalise the pairwise overlap of the level codebooks so the residual levels stay decoupled."""

    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.n_items = int(embeddings.shape[0])
        self.batch_per_rank = BATCH_PER_RANK
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"optg_loss": 0.0}

    def next_batch(self):
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > self.n_items:
            self.rng = np.random.default_rng(SEED + self.cursor // max(self.n_items, 1))
            self.cursor = 0
        idx = self.rng.permutation(self.n_items)[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def penalty(self, rq):
        books = [torch.nn.functional.normalize(_codebook(rq, l), dim=-1) for l in range(3)]
        loss = 0.0
        for a in range(3):
            for b in range(a + 1, 3):
                loss = loss + (books[a] @ books[b].t()).pow(2).mean()
        return loss

    def step(self, raw_module, weight):
        stats = {"optg_loss": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        rq = raw_module.rq
        loss = self.penalty(rq)
        params = [p for p in rq.parameters() if p.requires_grad]
        if params:
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads):
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                p.grad.add_(g, alpha=float(weight))
        stats = {"optg_loss": float(loss.detach())}
        self.last = stats
        return stats
