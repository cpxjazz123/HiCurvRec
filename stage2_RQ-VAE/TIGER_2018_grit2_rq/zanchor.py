"""Scale anchor for the collapsing quantiser variants: keep the encoder output norm near its initial scale."""
from __future__ import annotations

import numpy as np
import torch

COEFF = 1e-3
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10
TARGET_NORM = None  # measured from the first batch


class ZAnchorAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.n_items = int(embeddings.shape[0])
        self.batch_per_rank = BATCH_PER_RANK
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.target = None
        self.last = {"z_penalty": 0.0, "scale": 0.0}

    def next_batch(self):
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > self.n_items:
            self.rng = np.random.default_rng(SEED + self.cursor // max(self.n_items, 1))
            self.cursor = 0
        idx = self.rng.permutation(self.n_items)[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def step(self, raw_module, weight):
        stats = {"z_penalty": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        norms = z.norm(dim=-1)
        if self.target is None:
            self.target = float(norms.mean().detach())
        penalty = (norms.mean() - self.target).pow(2) / (self.target ** 2 + 1e-12)
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(penalty, enc_params, allow_unused=True)
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in enc_params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads if g is not None),
                             torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p, g in zip(enc_params, grads):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight) * scale)
        stats = {"z_penalty": float(penalty.detach()), "scale": float(scale), "target": self.target}
        self.last = stats
        return stats
