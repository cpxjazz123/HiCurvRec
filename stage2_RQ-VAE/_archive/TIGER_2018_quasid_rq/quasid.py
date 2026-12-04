"""Issue #354 group 3 (QuaSID): two-tower collaborative term with CVPM and HaMR."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COEFF = 0.10
TEMPERATURE = 0.10
MARGIN_BASE = 0.05
MARGIN_STEP = 0.05
BATCH_PER_RANK = 256
POSITIVES_PER_ITEM = 4
COLLAB = "results/research/issue354/collab_354.npz"
SEED = 42
GRAD_CAP = 0.10


class QuaSiDAux:
    """Collaborative tower over PPMI+SVD vectors, CVPM contrast and a Hamming-conditioned cosine margin."""

    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.repo_root = Path(repo_root)
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        collab = np.load(self.repo_root / COLLAB)
        self.collab = torch.from_numpy(collab["z"].astype(np.float32)).to(device)
        sim = F.normalize(self.collab, dim=-1) @ F.normalize(self.collab, dim=-1).t()
        sim.fill_diagonal_(-2.0)
        self.positives = torch.topk(sim, POSITIVES_PER_ITEM, dim=-1).indices
        self.tower = nn.Sequential(
            nn.Linear(self.collab.shape[1], 64), nn.GELU(), nn.Linear(64, 32)
        ).to(device)
        self.gen = torch.Generator(device="cpu").manual_seed(SEED)
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"quasid_loss": 0.0, "margin": 0.0, "scale": 0.0}

    def next_batch(self):
        total = self.batch_per_rank * self.world_size
        if self.cursor + total > self.n_items:
            self.rng = np.random.default_rng(SEED + self.cursor // max(self.n_items, 1))
            self.cursor = 0
        idx = self.rng.permutation(self.n_items)[self.cursor:self.cursor + total]
        self.cursor += total
        start = self.rank * self.batch_per_rank
        return idx[start:start + self.batch_per_rank]

    @staticmethod
    def hamming(codes_a: torch.Tensor, codes_b: torch.Tensor) -> torch.Tensor:
        return (codes_a != codes_b).sum(-1)

    @staticmethod
    def conflict_masks(codes: torch.Tensor, pos_mask: torch.Tensor | None = None):
        """Batch-local full / prefix-only collision pairs, excluding self and constructed positives.

        ``pos_mask`` is a [B, B] boolean matrix of constructed collaborative positives.
        """
        n = codes.shape[0]
        eq_full = (codes[:, None, :] == codes[None, :, :]).all(-1)
        eq_prefix = codes[:, None, 0] == codes[None, :, 0]
        eye = torch.eye(n, dtype=torch.bool, device=codes.device)
        pos = pos_mask if pos_mask is not None else torch.zeros(n, n, dtype=torch.bool, device=codes.device)
        pos = pos | pos.t()
        full = eq_full & ~eye & ~pos
        part = (eq_prefix & ~eq_full & ~eye & ~pos) | (eq_prefix & ~eq_full & ~eye & ~pos).T
        return full, part

    def step(self, raw_module, weight):
        stats = {"quasid_loss": 0.0, "margin": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        codes = raw_module.rq(z)[3]
        sem = F.normalize(z, dim=-1)
        col = F.normalize(self.tower(self.collab[items]), dim=-1)
        # CVPM: the same item is the positive for both towers.
        logits = sem @ col.t() / TEMPERATURE
        loss = F.cross_entropy(logits, torch.arange(len(idx), device=self.device))
        # HaMR: SID-colliding pairs get a cosine-distance margin; full collisions are pushed harder than
        # prefix-only collisions, and the same item plus constructed collaborative positives are masked out.
        pos_ids = self.positives[items]                       # [B, k] global ids
        pos_mask = (items[None, :, None] == pos_ids[:, None, :]).any(-1)  # [B, B] batch-local
        full, part = self.conflict_masks(codes, pos_mask)
        cos = sem @ sem.t()
        m_full = MARGIN_BASE + MARGIN_STEP * 3
        m_part = MARGIN_BASE + MARGIN_STEP * 1
        pen_full = F.relu(cos + m_full)[full].mean() if bool(full.any()) else torch.zeros((), device=self.device)
        pen_part = F.relu(cos + m_part)[part].mean() if bool(part.any()) else torch.zeros((), device=self.device)
        margin_used = m_full if bool(full.any()) else m_part
        loss = loss + pen_full + pen_part
        soft = raw_module.encoder.parameters()
        enc_params = [p for p in soft if p.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + list(self.tower.parameters()), allow_unused=True)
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
        for p, g in zip(self.tower.parameters(), grads[n_enc:]):
            if g is None:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(g, alpha=float(weight))
        stats = {"quasid_loss": float(loss.detach()), "margin": float(margin_used), "scale": float(scale)}
        self.last = stats
        return stats

    def checkpoint_state(self):
        return {"quasid_tower": {k: v.detach().cpu() for k, v in self.tower.state_dict().items()}}

    def identity(self):
        return {
            "collab_sha256": hashlib.sha256((self.repo_root / COLLAB).read_bytes()).hexdigest(),
            "coeff": COEFF, "temperature": TEMPERATURE,
            "margin": f"{MARGIN_BASE}+{MARGIN_STEP}*hamming",
            "positives_per_item": POSITIVES_PER_ITEM,
        }
