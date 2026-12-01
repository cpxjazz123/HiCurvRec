"""Issue #364: GRIT radius surrogate as an auxiliary on the frozen quantiser.

The learnable radius weights an auxiliary commitment term between the encoder output and the frozen
quantiser's selected centroid; the quantiser itself (hard forward, STE, codebooks) stays intact, so the
exported SID keeps the baseline geometry.
"""
from __future__ import annotations

import numpy as np
import torch

COEFF = 0.10
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10


class GritAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.n_items = int(embeddings.shape[0])
        self.batch_per_rank = BATCH_PER_RANK
        self.radius_logit = torch.nn.Parameter(torch.tensor(0.0))
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"grit_loss": 0.0, "radius": 0.0}

    def radius(self):
        return torch.sigmoid(self.radius_logit).clamp(1e-3, 1.0)

    def parameters(self):
        return [self.radius_logit]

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
        stats = {"grit_loss": 0.0, "radius": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        q, _, _, _ = raw_module.rq(z)
        r = self.radius()
        loss = r * (z - q.detach()).pow(2).mean()
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + [self.radius_logit], allow_unused=True)
        n_enc = len(enc_params)
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in enc_params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads[:n_enc] if g is not None),
                             torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p, g in zip(enc_params, grads[:n_enc]):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight) * scale)
        if grads[-1] is not None:
            if self.radius_logit.grad is None:
                self.radius_logit.grad = torch.zeros_like(self.radius_logit)
            self.radius_logit.grad.add_(grads[-1], alpha=float(weight))
        stats = {"grit_loss": float(loss.detach()), "radius": float(r.detach())}
        self.last = stats
        return stats
