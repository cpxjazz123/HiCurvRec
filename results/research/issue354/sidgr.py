"""Issue #354 group 5 (SI-DGR-style): prefix-tree structured generation regularised by graph information.

For each item the frozen baseline SID defines two prefix neighbours from the SAME two-code prefix
(the prefix-tree siblings) and the message is the mean PPMI+SVD collaborative vector of those
siblings; an InfoNCE term aligns the encoder with that prefix-conditioned message.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

COEFF = 0.10
TEMPERATURE = 0.10
BATCH_PER_RANK = 256
SEED = 42
GRAD_CAP = 0.10
BASELINE_SID = "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
COLLAB = "results/research/issue354/collab_354.npz"


def _codes(repo_root: Path, n_items: int) -> torch.Tensor:
    raw = json.loads((repo_root / BASELINE_SID).read_text())
    rows = sorted(raw.items(), key=lambda kv: int(kv[0]))
    if len(rows) != n_items:
        raise RuntimeError(f"baseline SID size {len(rows)} != items {n_items}")
    return torch.tensor([[int(c) for c in r[1][:3]] for r in rows], dtype=torch.long)


def prefix_siblings(codes: torch.Tensor) -> torch.Tensor:
    """The two-code prefix groups; each item receives the mean PPMI vector of its group."""
    prefix = codes[:, 0] * 256 + codes[:, 1]
    order = np.argsort(prefix.numpy(), kind="stable")
    groups: list[np.ndarray] = []
    pl = prefix.numpy()
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or pl[order[i]] != pl[order[start]]:
            groups.append(order[start:i])
            start = i
    return groups


class SidGRAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.repo_root = Path(repo_root)
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        collab = np.load(self.repo_root / COLLAB)
        self.z = torch.from_numpy(collab["z"].astype(np.float32)).to(device)
        codes = _codes(self.repo_root, self.n_items)
        groups = prefix_siblings(codes)
        messages = torch.zeros(self.n_items, self.z.shape[1])
        z_cpu = self.z.cpu()
        for g in groups:
            mean = z_cpu[torch.from_numpy(g)].mean(0, keepdim=True)
            messages[torch.from_numpy(g)] = mean
        self.messages = F.normalize(messages, dim=-1).to(device)
        gen = torch.Generator().manual_seed(SEED)
        proj = torch.nn.Linear(32, self.z.shape[1])
        with torch.no_grad():
            proj.weight.copy_(torch.randn(proj.weight.shape, generator=gen))
            proj.weight.copy_(F.normalize(proj.weight, dim=-1))
            proj.bias.zero_()
        self.proj = proj.to(device)
        for q in self.proj.parameters():
            q.requires_grad_(False)
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"sidgr_loss": 0.0, "scale": 0.0}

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
        stats = {"sidgr_loss": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        p = F.normalize(self.proj(z), dim=-1)
        msg = self.messages[items]
        logits = p @ msg.t() / TEMPERATURE
        loss = F.cross_entropy(logits, torch.arange(len(idx), device=self.device))
        enc_params = [q for q in raw_module.encoder.parameters() if q.requires_grad]
        grads = torch.autograd.grad(loss, enc_params)
        native = torch.sqrt(sum((q.grad.pow(2).sum() for q in enc_params if q.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads), torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for q, g in zip(enc_params, grads):
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            q.grad.add_(g, alpha=float(weight) * scale)
        stats = {"sidgr_loss": float(loss.detach()), "scale": float(scale)}
        self.last = stats
        return stats

    def checkpoint_state(self):
        return {"sidgr_proj": {k: v.detach().cpu() for k, v in self.proj.state_dict().items()}}

    def identity(self):
        return {
            "baseline_sid_sha256": hashlib.sha256((self.repo_root / BASELINE_SID).read_bytes()).hexdigest(),
            "collab_sha256": hashlib.sha256((self.repo_root / COLLAB).read_bytes()).hexdigest(),
            "coeff": COEFF, "temperature": TEMPERATURE,
            "message": "mean PPMI+SVD vector of the same two-code prefix siblings (frozen baseline SID)",
        }
