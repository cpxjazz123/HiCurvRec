"""Issue #354 group 3 (QuantGR-style): frozen-baseline SID codes as graph messages over a static kNN item graph."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COEFF = 0.10
TEMPERATURE = 0.10
BATCH_PER_RANK = 256
K_NEIGHBOURS = 10
SEED = 42
GRAD_CAP = 0.10
BASELINE_SID = "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"


def _baseline_codes(repo_root: Path, n_items: int) -> torch.Tensor:
    raw = json.loads((repo_root / BASELINE_SID).read_text())
    rows = sorted(raw.items(), key=lambda kv: int(kv[0]))
    if len(rows) != n_items:
        raise RuntimeError(f"baseline SID size {len(rows)} != items {n_items}")
    codes = torch.tensor([[int(c) for c in r[1][:3]] for r in rows], dtype=torch.long)
    return codes


def _knn(embeddings: torch.Tensor, k: int) -> torch.Tensor:
    x = F.normalize(embeddings, dim=-1)
    sim = x @ x.t()
    sim.fill_diagonal_(-2.0)
    return torch.topk(sim, k, dim=-1).indices


class QuantGRAux:
    """Messages = learned embedding of each frozen SID code, averaged over static kNN neighbours."""

    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.repo_root = Path(repo_root)
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        self.codes = _baseline_codes(self.repo_root, self.n_items).to(device)
        self.neighbours = _knn(self.embeddings, K_NEIGHBOURS)
        self.table = nn.ModuleList([nn.Embedding(256, 32) for _ in range(3)])
        self.table = self.table.to(device)
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"quantgr_loss": 0.0, "scale": 0.0}

    def message(self, idx: torch.Tensor) -> torch.Tensor:
        nb = self.neighbours[idx]                      # [B, k]
        codes = self.codes[nb]                          # [B, k, 3]
        msg = sum(self.table[l](codes[..., l]).mean(dim=1) for l in range(3)) / 3.0
        return msg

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
        stats = {"quantgr_loss": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = F.normalize(raw_module.encoder(self.embeddings[items]), dim=-1)
        msg = F.normalize(self.message(items), dim=-1)
        logits = z @ msg.t() / TEMPERATURE
        loss = F.cross_entropy(logits, torch.arange(len(idx), device=self.device))
        enc_params = [p for p in raw_module.encoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + list(self.table.parameters()))
        n_enc = len(enc_params)
        native = torch.sqrt(sum((p.grad.pow(2).sum() for p in enc_params if p.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads[:n_enc]), torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p, g in zip(enc_params, grads[:n_enc]):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight) * scale)
        for p, g in zip(self.table.parameters(), grads[n_enc:]):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight))
        stats = {"quantgr_loss": float(loss.detach()), "scale": float(scale)}
        self.last = stats
        return stats

    def checkpoint_state(self):
        return {f"table_{l}": {k: v.detach().cpu() for k, v in self.table[l].state_dict().items()} for l in range(3)}

    def identity(self):
        return {
            "baseline_sid_sha256": hashlib.sha256((self.repo_root / BASELINE_SID).read_bytes()).hexdigest(),
            "k": K_NEIGHBOURS, "coeff": COEFF, "temperature": TEMPERATURE,
            "message": "mean over kNN of the summed per-level SID code embeddings (frozen baseline SID)",
        }
