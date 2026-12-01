"""Issue #366: QINCo prefix modulation as an auxiliary on the frozen quantiser.

For the frozen quantiser's selected codes, each level's candidate is the code embedding plus a learnable
projection of the partial reconstruction; the modulated sum is aligned with the latent by InfoNCE. The
quantiser and the exported SID remain the baseline's.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

COEFF = 0.10
TEMPERATURE = 0.10
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10


class QincoAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.n_items = int(embeddings.shape[0])
        self.batch_per_rank = BATCH_PER_RANK
        self.proj = torch.nn.ModuleList([torch.nn.Linear(32, 32, bias=False) for _ in range(3)]).to(device)
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"qinco_loss": 0.0}

    def parameters(self):
        return list(self.proj.parameters())

    def next_batch(self):
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > self.n_items:
            self.rng = np.random.default_rng(SEED + self.cursor // max(self.n_items, 1))
            self.cursor = 0
        idx = self.rng.permutation(self.n_items)[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def modulated(self, raw_module, z: torch.Tensor) -> torch.Tensor:
        quant, _, _, codes = raw_module.rq(z)
        total = torch.zeros_like(z)
        partial = torch.zeros_like(z)
        for l, layer in enumerate(raw_module.rq.vq_layers):
            base = layer.get_code_embs()[codes[:, l].long()]
            total = total + base + self.proj[l](partial)
            partial = partial + base
        return total

    def step(self, raw_module, weight):
        stats = {"qinco_loss": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        m = self.modulated(raw_module, z)
        zn = F.normalize(z, dim=-1)
        mn = F.normalize(m, dim=-1)
        loss = F.cross_entropy(mn @ zn.t() / TEMPERATURE, torch.arange(len(idx), device=self.device))
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + list(self.proj.parameters()), allow_unused=True)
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
        for p, g in zip(self.proj.parameters(), grads[n_enc:]):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight))
        stats = {"qinco_loss": float(loss.detach())}
        self.last = stats
        return stats
