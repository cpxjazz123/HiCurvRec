"""Issue #351: continuous Jaccard-similarity regression on the pre-quantization encoder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

AUX_COEFF = 1.0
AUX_GRAD_CAP = 0.10
AUX_GRAD_FLOOR = 1e-12
AUX_BATCH_PER_RANK = 512
AUX_SEED = 42
HUBER_DELTA = 1.0


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(1 + cos)/2 for two [B, D] batches, row-aligned."""
    if a.shape != b.shape:
        raise ValueError("a and b must share the shape")
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return (1.0 + (a * b).sum(-1)) / 2.0


def jaccard_huber(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.huber_loss(pred, target, delta=HUBER_DELTA, reduction="mean")


class JaccardAux:
    """The frozen pair table plus the capped encoder-only regression step."""

    def __init__(self, repo_root: Path, arm: str, embeddings: torch.Tensor, device: torch.device,
                 world_size: int, rank: int, coeff: float = AUX_COEFF):
        root = Path(repo_root) / "results" / "research" / "issue351"
        data_path = root / "pairs_351.npz"
        if not data_path.is_file():
            raise FileNotFoundError("missing frozen #351 pair table: %s" % data_path)
        data = np.load(data_path)
        self.pair = data["pair"].astype(np.int64)
        self.target = torch.from_numpy(data["jaccard"].astype(np.float32))
        if self.pair.shape[0] != self.target.shape[0]:
            raise ValueError("pair and target lengths disagree")
        if (self.pair < 0).any() or (self.pair >= embeddings.shape[0]).any():
            raise ValueError("pair index out of range")
        if float(self.target.min()) < 0.0 or float(self.target.max()) > 1.0:
            raise ValueError("Jaccard targets must lie in [0, 1]")
        self.arm = arm
        self.coeff = float(coeff)
        self.enabled = self.coeff != 0.0
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.device = device
        self.embeddings = embeddings.to(device)
        self.batch_per_rank = AUX_BATCH_PER_RANK
        self.order = np.random.default_rng(AUX_SEED).permutation(len(self.pair))
        self.cursor = 0
        self.last = {"aux_loss": 0.0, "scale": 0.0, "aux_grad": 0.0, "native_grad": 0.0, "shifted": 0}

    def next_batch(self) -> np.ndarray:
        n = len(self.pair)
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > n:
            self.order = np.random.default_rng(AUX_SEED + self.cursor // max(n, 1)).permutation(n)
            self.cursor = 0
        idx = self.order[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def step(self, raw_module) -> dict:
        stats = {"aux_loss": 0.0, "scale": 0.0, "aux_grad": 0.0, "native_grad": 0.0, "shifted": 0}
        if not self.enabled:
            self.last = stats
            return stats
        idx = self.next_batch()
        pair = torch.from_numpy(self.pair[idx]).to(self.device)
        params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        a = raw_module.encoder(self.embeddings[pair[:, 0]])
        b = raw_module.encoder(self.embeddings[pair[:, 1]])
        pred = cosine_similarity(a, b)
        target = self.target[torch.from_numpy(idx)].to(self.device)
        loss = self.coeff * jaccard_huber(pred, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Jaccard auxiliary loss became non-finite")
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
                 "aux_grad": float(aux.detach()), "native_grad": float(native.detach()),
                 "shifted": int(scale > 0)}
        self.last = stats
        return stats
