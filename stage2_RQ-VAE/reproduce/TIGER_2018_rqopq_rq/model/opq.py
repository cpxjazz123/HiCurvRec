"""RQ-OPQ: one coarse residual quantizer followed by a two-subspace OPQ layer.

The author's ``FullDataOPQEncoder`` (``reprodce_data/code/onesearch-family/
rq-opq/rq_opq.py``) uses FAISS ``OPQ2,IVF1,PQ2x8``: an orthogonal rotation,
two 16-dimensional product-quantization subspaces, and two 256-entry codebooks.
The candidate keeps that math in PyTorch so it can be trained with the Stage 2
losses:

    r       = z - q0                         # coarse RQ residual
    u       = R @ r                          # R^T R = I
    [u1,u2] = u[:, :16], u[:, 16:]
    c_i     = argmin_k ||u_i - codebook_i[k]||^2
    q_opq   = R^T [codebook_1[c1]; codebook_2[c2]]
    q_total = q0 + q_opq

``R`` is a trainable ``32 x 32`` parameter; the trainer calls
``orthogonalize_()`` after every optimizer step so ``R^T R = I`` is maintained.
The OPQ codebooks are fitted by KMeans on the rotated residual subspaces at
initialization and updated jointly by the codebook/commitment losses.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as distributed
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from distances import build_distance
from losses.codebook import codebook_loss
from losses.commitment import commitment_loss

from .layers import VQLayer

#: The issue fixes the parent codebook dimension and the two 16-d subspaces.
CODEBOOK_DIM = 32
SUBSPACE_DIM = 16
SUBSPACES = 2


class OPQ2Layer(nn.Module):
    """Orthogonal rotation + two 16-d PQ codebooks on the residual."""

    def __init__(self, codebook_size: int = 256, dim: int = CODEBOOK_DIM,
                 subspaces: int = SUBSPACES, distance=None):
        super().__init__()
        if dim % subspaces != 0:
            raise ValueError("the OPQ rotation dimension must split evenly")
        self.dim = int(dim)
        self.subspaces = int(subspaces)
        self.sub_dim = self.dim // self.subspaces
        self.n_embed = int(codebook_size)
        self.distance = distance if distance is not None else build_distance()
        self.R = nn.Parameter(self._orthogonal(self.dim))
        # The author's FAISS OPQ2 uses IVF1, whose single centroid is subtracted
        # before PQ.  The paper's RQ-OPQ formula has no such centroid, so the
        # Stage 2 candidate keeps this at zero; the alignment harness can set it
        # to the author's IVF1 centroid for an exact code comparison.
        self.register_buffer("center", torch.zeros(self.dim))
        self.codebooks = nn.ModuleList(
            [nn.Embedding(self.n_embed, self.sub_dim) for _ in range(self.subspaces)]
        )

    @staticmethod
    def _orthogonal(dim: int) -> torch.Tensor:
        q, _ = torch.linalg.qr(torch.randn(dim, dim))
        return q

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """R @ x for a batch of row vectors."""
        return x @ self.R.t()

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """R^T @ x for a batch of row vectors."""
        return x @ self.R

    def orthogonalize_(self) -> None:
        """Project the learnable rotation back onto O(d) (QR)."""
        with torch.no_grad():
            q, _ = torch.linalg.qr(self.R.detach())
            self.R.data.copy_(q)

    def _code_level(self, residual: torch.Tensor):
        rotated = self.rotate(residual) - self.center
        parts = []
        indices = []
        code_vectors = []
        for sub in range(self.subspaces):
            part = rotated[:, sub * self.sub_dim:(sub + 1) * self.sub_dim]
            distances = self.distance(part, self.codebooks[sub].weight)
            index = distances.argmin(dim=-1)
            code = self.codebooks[sub](index)
            code_vectors.append(code)
            indices.append(index)
            parts.append((commitment_loss(part, code), codebook_loss(part, code)))
        hard = self.inverse(torch.cat(code_vectors, dim=-1) + self.center)
        return hard, parts, indices

    def forward(self, residual: torch.Tensor):
        hard, parts, indices = self._code_level(residual)
        # The decoder sees the hard OPQ reconstruction; the encoder gets the
        # straight-through residual gradient.
        quantized = residual + (hard - residual).detach()
        one_hots = [F.one_hot(index, self.n_embed) for index in indices]
        unused = sum(int((one_hot.sum(0) == 0).sum().item()) for one_hot in one_hots)
        return quantized, parts, unused, torch.stack(indices, dim=-1)

    def init_codebook(self, residual: torch.Tensor, device: torch.device):
        rotated = (self.rotate(residual.detach()) - self.center).cpu().numpy()
        for sub, codebook in enumerate(self.codebooks):
            part = rotated[:, sub * self.sub_dim:(sub + 1) * self.sub_dim]
            kmeans = KMeans(n_clusters=self.n_embed, n_init="auto").fit(part)
            codebook.weight.data.copy_(
                torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
            )
        return residual


class RQOPQ(nn.Module):
    """One RQ level + one OPQ2 level, exposing three SID codes."""

    def __init__(self, config: Any, distance=None):
        super().__init__()
        self.codebook_dim = int(config.codebook_dim)
        if self.codebook_dim != CODEBOOK_DIM:
            raise ValueError("RQ-OPQ fixes CODEBOOK_DIM=32, got %r" % (config.codebook_dim,))
        self.beta = float(config.beta)
        # The coarse level is RQ-Kmeans: no Sinkhorn assignment.
        self.coarse = VQLayer(
            int(config.codebook_size[0]) if not isinstance(config.codebook_size, int)
            else int(config.codebook_size),
            self.codebook_dim,
            self.beta,
            sk_epsilon=-1.0,
            sk_iters=-1,
            distance=distance,
        )
        self.opq = OPQ2Layer(
            codebook_size=int(config.codebook_size[-1])
            if not isinstance(config.codebook_size, int) else int(config.codebook_size),
            dim=self.codebook_dim,
            subspaces=SUBSPACES,
            distance=distance,
        )
        # The trainer walks ``vq_layers`` when toggling inference-only DDP stats.
        self.vq_layers = [self.coarse, self.opq]

    def mean_sigma(self):  # pragma: no cover - not a learned-sigma mechanism
        raise RuntimeError("RQ-OPQ has no learned sigma")

    def orthogonalize_(self) -> None:
        self.opq.orthogonalize_()

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        latent = x.view(-1, self.codebook_dim)
        q0, coarse_parts, coarse_unused, index0 = self.coarse(
            latent, infer_use_sk=infer_use_sk
        )
        residual = latent - q0
        q_opq, opq_parts, opq_unused, indices12 = self.opq(residual)
        quantized = q0 + q_opq
        parts = [coarse_parts, *opq_parts]
        tokens = torch.stack([index0, indices12[:, 0], indices12[:, 1]], dim=-1)
        return quantized, parts, coarse_unused + opq_unused, tokens

    def init_codebook(self, x: torch.Tensor, device: torch.device):
        residual = self.coarse.init_codebook(x, device)
        self.opq.init_codebook(residual, device)
        return residual
