"""Issue #353: mixed direct + Jaccard structural soft-label prediction head on the first two codes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_HIDDEN = 256
BATCH_PER_RANK = 256
SEED = 42


class MixPredAux:
    """The frozen mixed target table plus the STE quantised-code classification head."""

    def __init__(self, repo_root: Path, arm: str, embeddings: torch.Tensor, device: torch.device,
                 world_size: int, rank: int):
        root = Path(repo_root) / "results" / "research" / "issue353"
        path = root / "targets_353.npz"
        if not path.is_file():
            raise FileNotFoundError("missing frozen #353 targets: %s" % path)
        data = np.load(path)
        self.indptr = data["indptr"].astype(np.int64)
        self.indices = data["indices"].astype(np.int64)
        self.weights = data["data"].astype(np.float32)
        self.mode = data["mode"].astype(np.int64)
        n = len(self.mode)
        if len(self.indptr) != n + 1:
            raise ValueError("target table indptr disagrees with the item count")
        sums = np.add.reduceat(self.weights, self.indptr[:-1], axis=0) if len(self.weights) else np.zeros(n)
        sums[np.diff(self.indptr) == 0] = 0.0
        self.row_sum = sums
        if (sums[self.mode > 0] <= 0).any():
            raise ValueError("a non-empty anchor row has no target mass")
        self.anchors = np.flatnonzero(self.mode > 0)
        if len(self.anchors) == 0:
            raise ValueError("no anchor has a mixed target")
        self.device = device
        self.embeddings = embeddings.to(device)
        self.head = nn.Sequential(
            nn.Linear(int(32), HEAD_HIDDEN), nn.ReLU(), nn.Linear(HEAD_HIDDEN, n)
        ).to(device)
        self.batch_per_rank = BATCH_PER_RANK
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.order = np.random.default_rng(SEED).permutation(len(self.anchors))
        self.cursor = 0
        self.last = {"pred_loss": 0.0, "anchors": 0, "grad_norm": 0.0}

    def next_batch(self) -> np.ndarray:
        n = len(self.anchors)
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > n:
            self.order = np.random.default_rng(SEED + self.cursor // max(n, 1)).permutation(n)
            self.cursor = 0
        idx = self.order[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    def step(self, raw_module, weight: float) -> dict:
        stats = {"pred_loss": 0.0, "anchors": 0, "grad_norm": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        anchors = self.anchors[idx]
        x = self.embeddings[torch.from_numpy(anchors).to(self.device)]
        z = raw_module.encoder(x)
        q1, _, _, _ = raw_module.rq.vq_layers[0](z)
        residual = z - q1.detach()
        q2, _, _, _ = raw_module.rq.vq_layers[1](residual)
        logits = self.head(q1 + q2)
        log_probs = F.log_softmax(logits, dim=-1)
        target_loss = torch.zeros((), device=self.device)
        for row, anchor in enumerate(anchors.tolist()):
            lo, hi = self.indptr[anchor], self.indptr[anchor + 1]
            if hi <= lo:
                continue
            cols = torch.from_numpy(self.indices[lo:hi]).to(self.device)
            w = torch.from_numpy(self.weights[lo:hi]).to(self.device)
            w = w / w.sum()
            target_loss = target_loss - (w * log_probs[row, cols]).sum()
        loss = target_loss / len(idx)
        if not torch.isfinite(loss):
            raise RuntimeError("mixed prediction loss became non-finite")
        # Issue #353 frozen gradient budget: the encoder-side gradient is capped at 10% of the
        # native encoder gradient (the head itself is unconstrained).
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        head_params = list(self.head.parameters())
        grads = torch.autograd.grad(loss, enc_params + head_params)
        enc_grads, head_grads = grads[:len(enc_params)], grads[len(enc_params):]
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in enc_params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in enc_grads), torch.zeros((), device=self.device)))
        if float(native) >= 1e-12:
            scale = min(1.0, 0.10 * float(native) / (float(aux) + 1e-30))
        else:
            scale = 0.0
        for p, g in zip(enc_params, enc_grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight) * scale)
        for p, g in zip(head_params, head_grads):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight))
        with torch.no_grad():
            g = torch.sqrt(sum(p.grad.pow(2).sum() for p in head_params if p.grad is not None))
        stats = {"pred_loss": float(loss.detach()), "anchors": int(len(idx)),
                 "grad_norm": float(g.detach()), "weight": float(weight), "enc_scale": float(scale)}
        self.last = stats
        return stats
