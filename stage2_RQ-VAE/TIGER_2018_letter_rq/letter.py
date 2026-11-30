"""Issue #354 group 1 (LETTER): collaborative contrast + code-assignment diversity auxiliaries."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COLLAB_COEFF = 0.10
DIV_COEFF = 0.01
TEMPERATURE = 0.07
BATCH_PER_RANK = 512
SEED = 42
GRAD_CAP = 0.10


class LetterAux:
    """Training-side collaborative contrast and per-level code-usage diversity."""

    def __init__(self, repo_root: Path, arm: str, embeddings: torch.Tensor, device: torch.device,
                 world_size: int, rank: int):
        data = np.load(Path(repo_root) / "results/research/issue354/collab_354.npz")
        self.collab = torch.from_numpy(data["z"]).to(device)
        if self.collab.shape[0] != embeddings.shape[0]:
            raise ValueError("collaborative table disagrees with the item count")
        self.dim = self.collab.shape[1]
        self.device = device
        self.embeddings = embeddings.to(device)
        self.proj = nn.Linear(32, self.dim).to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"collab_loss": 0.0, "div_loss": 0.0, "scale": 0.0}

    def next_batch(self) -> np.ndarray:
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > self.n_items:
            self.rng = np.random.default_rng(SEED + self.cursor // max(self.n_items, 1))
            self.cursor = 0
        idx = self.rng.permutation(self.n_items)[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def step(self, raw_module, weight: float) -> dict:
        stats = {"collab_loss": 0.0, "div_loss": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        proj = F.normalize(self.proj(z), dim=-1)
        target = self.collab[items]
        logits = proj @ target.t() / TEMPERATURE
        collab_loss = F.cross_entropy(logits, torch.arange(len(idx), device=self.device))
        # per-level soft usage entropy (uniform usage lowers the negative entropy)
        div = torch.zeros((), device=self.device)
        for layer in raw_module.rq.vq_layers:
            d2 = layer._distances(z)
            q = torch.softmax(-d2, dim=-1)
            usage = q.mean(0)
            p = usage / usage.sum()
            div = div - (p * torch.log(p + 1e-12)).sum()
        div_loss = div / len(raw_module.rq.vq_layers)
        loss = COLLAB_COEFF * collab_loss + DIV_COEFF * div_loss
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        proj_params = list(self.proj.parameters())
        grads = torch.autograd.grad(loss, enc_params + proj_params)
        enc_grads, proj_grads = grads[:len(enc_params)], grads[len(enc_params):]
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in enc_params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in enc_grads), torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p, g in zip(enc_params, enc_grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight) * scale)
        for p, g in zip(proj_params, proj_grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight))
        stats = {"collab_loss": float(collab_loss.detach()), "div_loss": float(div_loss.detach()),
                 "scale": float(scale)}
        self.last = stats
        return stats
