"""Issue #342: the graph midpoint-deviation auxiliary loss on the pre-quantization encoder.

The module is deliberately separate from `train_rqvae.py` so the trainer diff stays a thin
integration and the mechanism has its own deterministic tests.  All constants are frozen; the
targets, the normalization scales and the quadruples come from
`results/research/issue342/midpoint_342.npz` (built by build_midpoint_342.py from the frozen 2018
training graph and the frozen baseline encoder).  The per-arm target file
`results/research/issue342/target_<ARM_NAME>.npy` is the only per-arm data difference: the real
`z_g` for the candidate, the within-layer permuted `z_perm` for the control.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

AUX_COEFF = 1.0          # the loss coefficient; 0.0 must reproduce the native loss/gradients
AUX_GRAD_CAP = 0.10      # the auxiliary encoder gradient is at most 10 % of the native encoder gradient
AUX_GRAD_FLOOR = 1e-12   # the near-zero native-gradient fallback threshold
AUX_BATCH_PER_RANK = 512 # the per-rank quadruple batch (global 2048 with four ranks)
AUX_SEED = 42
HUBER_DELTA = 1.0


def midpoint_deviation(latents: torch.Tensor) -> torch.Tensor:
    """Squared-distance midpoint deviation for a [B, 4, D] (A, M, B, C) latent batch.

    Δ = d(A,M)² + d(B,C)²/4 − (d(A,B)² + d(A,C)²)/2, with the squared Euclidean distances.
    """
    if latents.dim() != 3 or latents.shape[1] != 4:
        raise ValueError("latents must be [B, 4, D] in (A, M, B, C) order")
    a, m, b, c = latents.unbind(1)
    d_am = (a - m).pow(2).sum(-1)
    d_bc = (b - c).pow(2).sum(-1) / 4.0
    d_ab = (a - b).pow(2).sum(-1)
    d_ac = (a - c).pow(2).sum(-1)
    return d_am + d_bc - (d_ab + d_ac) / 2.0


def normalized_huber(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    return F.huber_loss(z_pred, z_target, delta=HUBER_DELTA, reduction="mean")


class MidpointAux:
    """The frozen quadruple data plus the capped encoder-only auxiliary step."""

    def __init__(self, repo_root: Path, arm: str, embeddings: torch.Tensor, device: torch.device,
                 world_size: int, rank: int, coeff: float = AUX_COEFF):
        base = Path(repo_root) / "results" / "research"
        data_path = base / "issue342" / "midpoint_342.npz"
        # Issue #343: the same frozen quadruples as #342; only the target file lives per issue
        target_path = None
        for issue_dir in ("issue343", "issue342"):
            candidate = base / issue_dir / ("target_%s.npy" % arm)
            if candidate.is_file():
                target_path = candidate
                break
        if target_path is None:
            raise FileNotFoundError("missing frozen target file for %s" % arm)
        if not data_path.is_file() or not target_path.is_file():
            raise FileNotFoundError("missing frozen #342 data: %s / %s" % (data_path, target_path))
        data = np.load(data_path)
        target = np.load(target_path).astype(np.float32)
        if target.shape[0] != data["quad"].shape[0]:
            raise ValueError("the target length disagrees with the quadruple table")
        mu_g, sd_g, mu_e, sd_e = (float(x) for x in data["mu_sd"])
        if not (sd_g > 0 and sd_e > 0):
            raise ValueError("the normalization scales must be positive")
        self.arm = arm
        self.quad = data["quad"].astype(np.int64)
        self.target = torch.from_numpy(target)
        self.mu_e, self.sd_e = mu_e, sd_e
        self.mu_g, self.sd_g = mu_g, sd_g
        self.coeff = float(coeff)
        self.enabled = self.coeff != 0.0
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.device = device
        self.embeddings = embeddings.to(device)
        self.batch_per_rank = AUX_BATCH_PER_RANK
        self.order = np.random.default_rng(AUX_SEED).permutation(len(self.quad))
        self.cursor = 0
        self.last = {"aux_loss": 0.0, "scale": 0.0, "aux_grad": 0.0, "native_grad": 0.0,
                     "shifted": 0}

    def next_batch(self) -> np.ndarray:
        n = len(self.quad)
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > n:
            self.order = np.random.default_rng(AUX_SEED + self.cursor // max(n, 1)).permutation(n)
            self.cursor = 0
        idx = self.order[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def step(self, raw_module) -> dict:
        """One auxiliary contribution: the capped encoder-only gradient add.  Returns the stats."""
        stats = {"aux_loss": 0.0, "scale": 0.0, "aux_grad": 0.0, "native_grad": 0.0,
                 "shifted": 0}
        if not self.enabled:
            self.last = stats
            return stats
        idx = self.next_batch()
        quad = torch.from_numpy(self.quad[idx]).to(self.device)
        items = quad.reshape(-1)
        params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        encoded = raw_module.encoder(self.embeddings[items]).view(len(idx), 4, -1)
        delta = midpoint_deviation(encoded)
        z_e = (delta - self.mu_e) / self.sd_e
        target = self.target[torch.from_numpy(idx)].to(self.device)
        loss = self.coeff * normalized_huber(z_e, target)
        if not torch.isfinite(loss):
            raise RuntimeError("midpoint auxiliary loss became non-finite")
        grads = torch.autograd.grad(loss, params)
        if self.world_size > 1:
            for g in grads:
                torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.SUM)
                g.div_(self.world_size)
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads), torch.zeros((), device=self.device)))
        if float(native) >= AUX_GRAD_FLOOR:
            scale = min(1.0, AUX_GRAD_CAP * float(native) / (float(aux) + 1e-30))
        else:
            scale = 0.0
        for p, g in zip(params, grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=scale)
        stats = {"aux_loss": float(loss.detach()), "scale": float(scale),
                 "aux_grad": float(aux.detach()) if scale > 0 else float(aux.detach()),
                 "native_grad": float(native.detach()), "shifted": int(scale > 0)}
        self.last = stats
        return stats
