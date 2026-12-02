"""Issue #354 group 6 (DRQ-style): adaptive residual depth, encouraging the third level to carry only what the first two cannot."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

COEFF = 0.05
TEMPERATURE = 1.0
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10


class DRQAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"drq_loss": 0.0, "scale": 0.0}

    def next_batch(self):
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > self.n_items:
            self.rng = np.random.default_rng(SEED + self.cursor // max(self.n_items, 1))
            self.cursor = 0
        idx = self.rng.permutation(self.n_items)[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    @staticmethod
    def residual_ratio(raw_module, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = z
        sizes = []
        for layer in raw_module.rq.vq_layers:
            q, _, _, _ = layer(r, False)
            r = r - q
            sizes.append(r)
        r1, r2 = sizes[0], sizes[1]
        ratio = (r2.pow(2).sum(-1)) / (r1.pow(2).sum(-1) + 1e-8)
        return ratio.mean(), r2

    def step(self, raw_module, weight):
        stats = {"drq_loss": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        ratio, _ = self.residual_ratio(raw_module, z)
        loss = ratio
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        code_params = [p for p in raw_module.rq.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + code_params, allow_unused=True)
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
        for p, g in zip(code_params, grads[n_enc:]):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight))
        stats = {"drq_loss": float(loss.detach()), "scale": float(scale)}
        self.last = stats
        return stats
