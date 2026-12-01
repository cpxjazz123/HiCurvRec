"""Issue #354 group 1 (LETTER, #357): quantised alignment + constrained codebook clustering contrast.

Diversity follows the paper's Eq. (4) and its `vq.py::diversity_loss_main_entry`:
a capacity-constrained k-means partitions the codebook rows, each item looks up the cluster of its
selected codeword, a seeded same-cluster codeword (never the selected one) is the positive target,
and the quantised vector scored against the full codebook forms the cross-entropy logits with the
current codeword masked.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

COEFF_COLLAB = 0.10
COEFF_DIV = 0.01
TEMPERATURE = 0.07
BATCH_PER_RANK = 256
COLLAB = "results/research/issue354/collab_354.npz"
SEED = 42
GRAD_CAP = 0.10

CLUSTERS = 10          # reference: 10 clusters over the codebook for the diversity labels
KMEANS_ITERS = 10


def constrained_labels(codebook, n_clusters=CLUSTERS, seed=SEED):
    """Capacity-constrained k-means labels over the codebook rows.

    Mirrors LETTER's ``vq.py::constrained_km`` size bounds (``size_min = min(N // (2 * k), 50)``,
    ``size_max = 4 * size_min``) with a deterministic farthest-point seeding so the arm does not
    depend on the unavailable ``k_means_constrained`` package. The tested invariants are
    determinism and the capacity bounds, not bitwise agreement with that package.
    """
    x = codebook.detach().cpu().double().numpy()
    n = x.shape[0]
    size_min = min(n // (n_clusters * 2), 50)
    size_max = max(size_min * 4, 1)
    rng = np.random.default_rng(seed)
    centers = np.empty((n_clusters, x.shape[1]), dtype=x.dtype)
    centers[0] = x[int(rng.integers(n))]
    closest = ((x - centers[0]) ** 2).sum(1)
    for c in range(1, n_clusters):
        centers[c] = x[int(np.argmax(closest))]
        closest = np.minimum(closest, ((x - centers[c]) ** 2).sum(1))
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(KMEANS_ITERS):
        cost = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        order = np.argsort(cost.min(1), kind="stable")
        labels = np.full(n, -1, dtype=np.int64)
        counts = np.zeros(n_clusters, dtype=np.int64)
        for i in order:
            for c in np.argsort(cost[i], kind="stable"):
                if counts[c] < size_max:
                    labels[i] = c
                    counts[c] += 1
                    break
        for c in range(n_clusters):
            if counts[c] >= size_min:
                continue
            for i in np.argsort(cost[:, c], kind="stable"):
                if counts[c] >= size_min:
                    break
                if labels[i] != c and counts[labels[i]] > size_min:
                    counts[labels[i]] -= 1
                    labels[i] = c
                    counts[c] += 1
        centers = np.stack([x[labels == c].mean(0) if counts[c] else centers[c]
                            for c in range(n_clusters)])
    return labels


def eq4_diversity(x_q, indices, codebook, labels, rng):
    """LETTER Eq. (4): same-cluster codeword contrastive cross-entropy with the self codeword masked."""
    n_codes = int(codebook.shape[0])
    pos = []
    for i in indices.detach().cpu().tolist():
        members = np.nonzero(labels == labels[i])[0]
        others = [int(m) for m in members if int(m) != int(i)]
        if not others:
            others = [m for m in range(n_codes) if m != int(i)]
        pos.append(others[int(rng.integers(len(others)))])
    y = torch.tensor(pos, device=x_q.device, dtype=torch.long)
    logits = x_q @ codebook.t()
    mask = torch.zeros_like(logits)
    mask[torch.arange(len(indices), device=x_q.device), indices] = 1e12
    return F.cross_entropy(logits - mask, y)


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
        # Fixed dimension adaptation 32 -> 64 (the frozen teacher is 64-d): a seeded
        # orthonormal projection with no gradient. The co-alignment objective reaches the
        # quantised path through q; the projection itself is not a trainable parameter and
        # never needs an optimizer.
        gen = torch.Generator().manual_seed(SEED)
        basis = torch.randn(self.collab.shape[1], 32, generator=gen)
        q_basis, _ = torch.linalg.qr(basis)            # 64 x 32 orthonormal columns
        self.proj_weight = q_basis.to(device)          # 64 x 32
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self._labels: dict[int, np.ndarray] = {}
        self._labels_epoch: int | None = None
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

    def _labels_for(self, layer):
        return self._labels[id(layer)]

    def _refresh_labels(self, raw_module):
        """Re-cluster every level from the current codebook at the epoch entry."""
        self._labels = {id(layer): constrained_labels(layer.embed.weight)
                        for layer in raw_module.rq.vq_layers}

    def step(self, raw_module, weight, epoch=None):
        stats = {"collab": 0.0, "div": 0.0, "scale": 0.0}
        if weight <= 0.0:
            self.last = stats
            return stats
        if epoch is not None and self._labels_epoch != epoch:
            self._refresh_labels(raw_module)
            self._labels_epoch = epoch
        idx = self.next_batch()
        items = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        z = raw_module.encoder(self.embeddings[items])
        q, _, _, _ = raw_module.rq(z)           # quantised representation (LETTER Eq. 3 target)
        p = F.normalize(q @ self.proj_weight.t(), dim=-1)
        logits = p @ self.collab.t() / TEMPERATURE
        collab_loss = F.cross_entropy(logits, torch.arange(len(idx), device=self.device))
        # LETTER Eq. (4): same-cluster codeword contrastive loss per level. The cluster labels are
        # computed once from the initial codebook (the reference clusters at initialisation); the
        # quantised vector (STE) carries the encoder gradient, the codebook gradient flows through
        # the logits matmul.
        residuals = self.level_residuals(raw_module, z)
        div = 0.0
        for layer, r in zip(raw_module.rq.vq_layers, residuals):
            cost = layer._distances(r)
            ind = layer._indices(cost, False)
            q_level = r + (layer.embed(ind) - r).detach()
            key = id(layer)
            if key not in self._labels:
                self._labels[key] = constrained_labels(layer.embed.weight)
            div = div + eq4_diversity(q_level, ind, layer.embed.weight, self._labels[key], self.rng)
        div_loss = div / len(residuals)
        loss = COEFF_COLLAB * collab_loss + COEFF_DIV * div_loss
        enc_params = [p_ for p_ in raw_module.encoder.parameters() if p_.requires_grad]
        code_params = [p_ for layer_ in raw_module.rq.vq_layers for p_ in layer_.parameters()
                       if p_.requires_grad]
        grads = torch.autograd.grad(loss, enc_params + code_params, allow_unused=True)
        n_enc = len(enc_params)
        n_code = len(code_params)
        native = torch.sqrt(sum((p_.grad.pow(2).sum() for p_ in enc_params if p_.grad is not None),
                                torch.zeros((), device=self.device)))
        aux = torch.sqrt(sum((g.pow(2).sum() for g in grads[:n_enc + n_code] if g is not None),
                             torch.zeros((), device=self.device)))
        scale = min(1.0, GRAD_CAP * float(native) / (float(aux) + 1e-30)) if float(native) > 1e-12 else 0.0
        for p_, g in list(zip(enc_params, grads[:n_enc])) + list(zip(code_params, grads[n_enc:n_enc + n_code])):
            if g is None:
                continue
            if p_.grad is None:
                p_.grad = torch.zeros_like(p_)
            p_.grad.add_(g, alpha=float(weight) * scale)
        stats = {"collab": float(collab_loss.detach()), "div": float(div_loss.detach()), "scale": float(scale)}
        self.last = stats
        return stats

    def checkpoint_state(self):
        return {"letter2_proj": {k: v.detach().cpu() for k, v in self.proj.state_dict().items()}}

    def identity(self):
        return {"collab_sha256": hashlib.sha256((self.repo_root / COLLAB).read_bytes()).hexdigest(),
                "coeff_collab": COEFF_COLLAB, "coeff_div": COEFF_DIV, "temperature": TEMPERATURE,
                "alignment": "quantised representation (LETTER Eq. 3) through a fixed seeded 32->64 orthonormal projection",
                "diversity": "LETTER Eq. 4: per-epoch capacity-constrained codebook clustering + seeded same-cluster codeword contrastive CE", "clusters": CLUSTERS, "kmeans_iters": KMEANS_ITERS}
