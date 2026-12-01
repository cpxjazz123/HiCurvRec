"""Issue #354 group 1 (LETTER, #355/#357 fixed): per-level residual diversity + quantised alignment."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

COEFF_COLLAB = 0.10
COEFF_DIV = 0.01
TEMPERATURE = 0.07
TAU_DIST = 0.1
BATCH_PER_RANK = 256
COLLAB = "results/research/issue354/collab_354.npz"
SEED = 42
GRAD_CAP = 0.10


class LetterAux:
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
        self.collab = F.normalize(self.collab, dim=-1)
        self.proj = torch.nn.Linear(32, self.collab.shape[1]).to(device)
        nn_init = torch.nn.init
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(self.proj.weight.shape[0], self.proj.weight.shape[1]))
            self.proj.bias.zero_()
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"collab": 0.0, "div": 0.0, "scale": 0.0}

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
    def level_residuals(raw_module, z: torch.Tensor):
        """Residual input to every level, mirroring RQLayer.forward (STE retained in the values)."""
        residuals = []
        r = z
        for layer in raw_module.rq.vq_layers:
            residuals.append(r)
            q, _, _, _ = layer(r, False)
            r = r - q
        return residuals

    def step(self, raw_module, weight):
        stats = {"collab": 0.0, "div": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        q, _, _, _ = raw_module.rq(z)           # quantised representation (LETTER Eq. 3 target)
        p = F.normalize(self.proj(q), dim=-1)
        logits = p @ self.collab.t() / TEMPERATURE
        collab_loss = F.cross_entropy(logits, torch.arange(len(idx), device=self.device))
        # Differentiable constrained-assignment contrast (LETTER Eq. 4): a Sinkhorn-balanced soft
        # assignment per level, then the usage KL to the uniform codeword target. The assignment
        # matrix carries gradients back to the encoder and the codebooks.
        residuals = self.level_residuals(raw_module, z)
        div = 0.0
        for layer, r in zip(raw_module.rq.vq_layers, residuals):
            dist = layer._distances(r).float()
            kernel = torch.exp(-dist / TAU_DIST)
            u = torch.ones(kernel.shape[0], 1, device=kernel.device)
            v = torch.ones(kernel.shape[1], 1, device=kernel.device)
            for _ in range(5):
                u = 1.0 / (kernel @ v + 1e-9)
                v = 1.0 / (kernel.t() @ u + 1e-9)
            soft = u * kernel * v.t()
            soft = soft / soft.sum(-1, keepdim=True).clamp_min(1e-9)
            usage = soft.mean(0)
            target = torch.full_like(usage, 1.0 / layer.n_embed)
            div = div + F.kl_div((usage + 1e-12).log(), target, reduction="sum")
        div_loss = div / len(residuals)
        loss = COEFF_COLLAB * collab_loss + COEFF_DIV * div_loss
        enc_params = [p_ for p_ in raw_module.encoder.parameters() if p_.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + list(self.proj.parameters()), allow_unused=True)
        n_enc = len(enc_params)
        native = torch.sqrt(sum((p_.grad.pow(2).sum() for p_ in enc_params if p_.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads[:n_enc] if g is not None),
                             torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p_, g in zip(enc_params, grads[:n_enc]):
            if g is None:
                continue
            if p_.grad is None:
                p_.grad = torch.zeros_like(p_)
            p_.grad.add_(g, alpha=float(weight) * scale)
        for p_, g in zip(self.proj.parameters(), grads[n_enc:]):
            if g is None:
                continue
            if p_.grad is None:
                p_.grad = torch.zeros_like(p_)
            p_.grad.add_(g, alpha=float(weight))
        stats = {"collab": float(collab_loss.detach()), "div": float(div_loss.detach()), "scale": float(scale)}
        self.last = stats
        return stats

    def checkpoint_state(self):
        return {"letter2_proj": {k: v.detach().cpu() for k, v in self.proj.state_dict().items()}}

    def identity(self):
        return {"collab_sha256": hashlib.sha256((self.repo_root / COLLAB).read_bytes()).hexdigest(),
                "coeff_collab": COEFF_COLLAB, "coeff_div": COEFF_DIV, "temperature": TEMPERATURE,
                "alignment": "quantised representation (LETTER Eq. 3)",
                "diversity": "per-level Sinkhorn-balanced soft-assignment usage KL (differentiable, LETTER Eq. 4)"}
