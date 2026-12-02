"""Issue #354 group 7, #363: R3-VAE SC (semantic cohesion) and PD (preference discrimination) objectives.

SC: the quantised representation of an item must stay close to the mean collaborative vector of its
    PPMI neighbours (cohesion inside the codeword neighbourhood).
PD: a margin separates the quantised representation of the item from its strongest in-batch negative
    while staying close to its collaborative positive (preference discrimination).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

COEFF_SC = 0.05
COEFF_PD = 0.05
TEMPERATURE = 0.10
MARGIN = 0.10
BATCH_PER_RANK = 256
COLLAB = "results/research/issue354/collab_354.npz"
SEED = 42
GRAD_CAP = 0.10


class R3SCAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.repo_root = Path(repo_root)
        self.device = device
        self.embeddings = embeddings.to(device)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.batch_per_rank = BATCH_PER_RANK
        self.n_items = int(embeddings.shape[0])
        collab = np.load(self.repo_root / COLLAB)
        z = torch.from_numpy(collab["z"].astype(np.float32))
        z = F.normalize(z, dim=-1)
        sim = z @ z.t()
        sim.fill_diagonal_(-2.0)
        self.positives = torch.topk(sim, 4, dim=-1).indices            # CPU index for the CPU table
        self.neighbour_mean = F.normalize(z[self.positives].mean(1), dim=-1).to(device)
        self.positives = self.positives.to(device)
        self.proj = torch.nn.Linear(32, z.shape[1]).to(device)
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self.last = {"sc": 0.0, "pd": 0.0, "scale": 0.0}

    def parameters(self):
        return list(self.proj.parameters())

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
        stats = {"sc": 0.0, "pd": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        q, _, _, _ = raw_module.rq(z)
        p = F.normalize(self.proj(q), dim=-1)
        target = self.neighbour_mean[items]
        sc = F.cross_entropy(p @ target.t() / TEMPERATURE, torch.arange(len(idx), device=self.device))
        qn = F.normalize(q.detach(), dim=-1)
        pos = self.positives[items][:, 0]
        q_pos = F.normalize(raw_module.rq(raw_module.encoder(self.embeddings[pos]))[0].detach(), dim=-1)
        sim_pos = (qn * q_pos).sum(-1, keepdim=True)
        sim_all = qn @ qn.t()
        sim_all.fill_diagonal_(-2.0)
        hardest = sim_all.max(-1, keepdim=True).values
        # the positive must be closer than the hardest negative by MARGIN (issue 472)
        pd = F.relu(hardest - sim_pos + MARGIN).mean()
        loss = COEFF_SC * sc + COEFF_PD * pd
        enc_params = [p_ for p_ in raw_module.encoder.parameters() if p_.requires_grad]
        rq_params = [p_ for p_ in raw_module.rq.parameters() if p_.requires_grad]
        proj_params = list(self.proj.parameters())
        params = enc_params + rq_params + proj_params
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        n_enc = len(enc_params)
        n_rq = len(rq_params)
        # The constraint acts on q = quantize(encoder(x)), so the codebooks receive
        # their share of the SC/PD gradient too (no encoder-only filtering).  The
        # paper states no warmup or gradient cap: everything applies from epoch 1.
        for p_, g in zip(params, grads):
            if g is None:
                continue
            if p_.grad is None:
                p_.grad = torch.zeros_like(p_)
            p_.grad.add_(g, alpha=float(weight))
        zero = torch.zeros((), device=self.device)
        enc_norm = torch.sqrt(sum((g.pow(2).sum() for g in grads[:n_enc] if g is not None), zero)).item()
        rq_norm = torch.sqrt(sum((g.pow(2).sum() for g in grads[n_enc:n_enc + n_rq] if g is not None), zero)).item()
        aux_grad_norm = torch.sqrt(sum((g.pow(2).sum() for g in grads if g is not None), zero)).item()
        stats = {"sc": float(sc.detach()), "pd": float(pd.detach()), "scale": 1.0,
                 "coeff_sc": COEFF_SC, "coeff_pd": COEFF_PD,
                 "sim_pos_mean": float(sim_pos.detach().mean()),
                 "sim_hardest_mean": float(hardest.detach().mean()),
                 "aux_grad_norm": float(aux_grad_norm),
                 "encoder_grad_norm": float(enc_norm),
                 "codebook_grad_norm": float(rq_norm)}
        self.last = stats
        return stats

    def identity(self):
        return {"collab_sha256": hashlib.sha256((self.repo_root / COLLAB).read_bytes()).hexdigest(),
                "coeff_sc": COEFF_SC, "coeff_pd": COEFF_PD, "margin": MARGIN, "temperature": TEMPERATURE}
