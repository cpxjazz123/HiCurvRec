"""Issue #365: Rotation Trick as an auxiliary backward proxy on the frozen quantiser.

The commitment term keeps its forward value, but the gradient delivered to the encoder is rotated in the
(q, z) plane and norm-preserving, exactly the paper's surrogate, applied to an auxiliary signal only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

COEFF = 0.10
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10
EPS = 1e-6


class _RotCommit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, q):
        loss = (z - q).pow(2).mean()
        zn = z.norm(dim=-1, keepdim=True)
        qn = q.norm(dim=-1, keepdim=True)
        safe = (zn > EPS) & (qn > EPS)
        u = q / qn.clamp_min(EPS)
        v = z / zn.clamp_min(EPS)
        w = u - v
        ww = (w * w).sum(-1, keepdim=True)
        collinear = ww < 1e-8
        ctx.save_for_backward(z, q, w, ww, collinear, safe)
        return loss

    @staticmethod
    def backward(ctx, grad):
        z, q, w, ww, collinear, safe = ctx.saved_tensors
        base = 2 * (z - q) / z.numel()
        proj = (base * w).sum(-1, keepdim=True)
        rotated = base - 2 * proj * w / ww.clamp_min(1e-8)
        rotated = torch.where(collinear, base, rotated)
        g = torch.where(safe, rotated, base)
        return g * grad, torch.zeros_like(q)


class RotAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.n_items = int(embeddings.shape[0])
        self.batch_per_rank = BATCH_PER_RANK
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"rot_loss": 0.0}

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
        stats = {"rot_loss": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        q, _, _, _ = raw_module.rq(z)
        loss = _RotCommit.apply(z, q.detach())
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params, allow_unused=True)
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
        stats = {"rot_loss": float(loss.detach())}
        self.last = stats
        return stats
