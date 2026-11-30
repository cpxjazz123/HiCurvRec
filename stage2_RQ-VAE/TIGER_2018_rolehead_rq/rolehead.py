"""Issue #345: multi-label local-topology role head on the cumulative L1+L2 quantised prefix.

The head's only input is the sum of the first two quantisation levels' output vectors (the STE
path): no pre-quantisation latent, no L3, no item id/degree/adjacency.  The head is Stage2-only; the
auxiliary gradient is capped at 10 % of the native encoder gradient; the codebook update rule is
untouched (the STE carries no gradient into the embeddings).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROLES = ("tri_out", "tri_mid", "chain_head", "chain_mid", "chain_tail", "common_pred", "common_succ")
N_ROLES = len(ROLES)
SAMPLE = 1024
CAP = 0.10
FLOOR = 1e-12
SEED = 42
DATA_FILE = ("results", "research", "issue345", "roles_345.npz")


class RoleHead(nn.Module):
    def __init__(self, dim: int = 32, roles: int = N_ROLES):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(dim), 64), nn.ReLU(), nn.Linear(64, int(roles)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def prefix_quantized(raw_module, embeddings: torch.Tensor) -> torch.Tensor:
    """The cumulative L1+L2 quantised vector via the existing STE path (the sole head input)."""
    x = raw_module.encoder(embeddings)
    q0, _, _, _ = raw_module.rq.vq_layers[0](x)
    residual = x - q0
    q1, _, _, _ = raw_module.rq.vq_layers[1](residual)
    return q0 + q1


class RoleAux:
    def __init__(self, repo_root: Path, device: torch.device, sample: int = SAMPLE,
                 coeff: float = 1.0):
        path = Path(repo_root).joinpath(*DATA_FILE)
        if not path.is_file():
            raise FileNotFoundError("missing the frozen #345 roles: %s" % path)
        data = np.load(path)
        self.labels = torch.from_numpy(data["labels"].astype(np.float32)).to(device)
        pos = self.labels.sum(dim=0)
        neg = self.labels.shape[0] - pos
        self.pos_weight = (neg / torch.clamp(pos, min=1.0)).to(device)
        self.sample = int(sample)
        self.coeff = float(coeff)
        self.enabled = self.coeff != 0.0
        self.device = device
        self.order = np.random.default_rng(SEED).permutation(self.labels.shape[0])
        self.cursor = 0
        self.last = {"loss": 0.0, "scale": 0.0, "aux_grad": 0.0, "native_grad": 0.0,
                     "pos_rates": pos.tolist()}

    def next_batch(self) -> np.ndarray:
        n = self.labels.shape[0]
        if self.cursor + self.sample > n:
            self.order = np.random.default_rng(SEED + 1 + self.cursor // max(n, 1)).permutation(n)
            self.cursor = 0
        idx = self.order[self.cursor:self.cursor + self.sample]
        self.cursor += self.sample
        return idx

    def step(self, raw_module, all_embeddings: torch.Tensor, head: RoleHead,
             world_size: int) -> dict:
        stats = {"loss": 0.0, "scale": 0.0, "aux_grad": 0.0, "native_grad": 0.0}
        if not self.enabled:
            self.last = {**self.last, **stats}
            return stats
        idx = torch.from_numpy(self.next_batch())
        z = prefix_quantized(raw_module, all_embeddings[idx].to(self.device))
        logits = head(z)
        loss = self.coeff * F.binary_cross_entropy_with_logits(
            logits, self.labels[idx], pos_weight=self.pos_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("role auxiliary loss became non-finite")
        params = [p for p in raw_module.encoder.parameters() if p.requires_grad] + \
                 [p for p in head.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, params)
        if world_size > 1:
            for g in grads:
                torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.SUM)
                g.div_(world_size)
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads), torch.zeros((), device=self.device)))
        if float(native) >= FLOOR:
            scale = min(1.0, CAP * float(native) / (float(aux) + 1e-30))
        else:
            scale = 0.0
        for p, g in zip(params, grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=scale)
        stats = {"loss": float(loss.detach()), "scale": float(scale),
                 "aux_grad": float(aux.detach()), "native_grad": float(native.detach())}
        self.last = {**self.last, **stats}
        return stats
