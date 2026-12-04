"""Issue #354 group 2 (CoST-style): quantisation-fidelity contrast between z and its quantised vector."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

COEFF = 0.10
TEMPERATURE = 0.10
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10


class CostAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"cost_loss": 0.0, "scale": 0.0}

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
        stats = {"cost_loss": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        q, _, _, _ = raw_module.rq(z)  # STE path; the last level keeps its Sinkhorn in training
        zn = F.normalize(z, dim=-1)
        qn = F.normalize(q, dim=-1)
        logits = qn @ zn.t() / TEMPERATURE
        labels = torch.arange(len(idx), device=self.device)
        loss = F.cross_entropy(logits, labels)
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params)
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in enc_params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads), torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p, g in zip(enc_params, grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight) * scale)
        stats = {"cost_loss": float(loss.detach()), "scale": float(scale)}
        self.last = stats
        return stats
