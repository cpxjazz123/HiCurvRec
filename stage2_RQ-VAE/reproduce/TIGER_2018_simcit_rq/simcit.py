"""SimCIT: contrastive residual tokenizer (arXiv:2506.16683v1, Issue #965).

Paper mechanism (``reprodce_data/md/27_SimCIT.md`` L89-126, L250):

* no reconstruction / commitment / codebook losses -- the tokenizer is trained by
  one NT-Xent objective only;
* a shared residual codebook is queried at every level with Gumbel-softmax
  ``c_l^k = softmax_k((-||r_l - e_k||^2 + eps_l) / alpha)`` and
  ``r_{l+1} = r_l - sum_k c_l^k e_k``; ``alpha`` is annealed exponentially from
  0.2 towards 0;
* inference/export use the hard ``argmin`` token;
* the contrastive loss is computed after a projection head ``g`` on both the
  continuous and the quantised view, ``tau = 0.1``.

Adaptations (recorded in the alignment evidence):

* one frozen Sentence-T5 768-d view instead of the paper's multi-view fusion;
* codebook 3 levels x 256 codes x 32 dims (paper K=48, latent 96). The paper's
  "shared codebooks across the three levels" was tried first and collapsed at
  levels 1-2 with 256 codes in 32-d (the 50-epoch sentinel reached active
  [48, 13, 7]); the minimal fix is one 256x32 codebook per level, which is the
  frozen project spec and keeps the paper's residual equations unchanged;
* batch 4096 instead of 256, latent 32 instead of 96;
* no projection-head width is given by the paper: 32 -> 128 -> 32 is used.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F


class _MLP(nn.Module):
    """Sequential MLP exposed as ``mlp`` (the framework's checkpoint contract)."""

    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        for index, (source, target) in enumerate(zip(sizes[:-1], sizes[1:])):
            modules.append(nn.Linear(int(source), int(target)))
            if index + 1 < len(sizes) - 1:
                modules.append(nn.ReLU())
        self.mlp = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _Codebook(nn.Module):
    """One level's table; ``embed.weight`` is the framework's checkpoint key."""

    def __init__(self, size: int, dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(int(size), int(dim))


def _mlp(sizes: list[int]) -> _MLP:
    return _MLP(sizes)


class SimCITQuantizer(nn.Module):
    """Shared residual codebook with Gumbel-softmax training assignments."""

    def __init__(self, levels: int, codebook_size: int, codebook_dim: int) -> None:
        super().__init__()
        self.levels = int(levels)
        self.n_embed = int(codebook_size)
        self.dim = int(codebook_dim)
        # One 256x32 codebook per level (frozen project spec). A single matrix
        # shared by all levels collapsed at levels 1-2 under 256 codes in 32-d.
        self.layers = nn.ModuleList([_Codebook(self.n_embed, self.dim)
                                     for _ in range(self.levels)])
        for layer in self.layers:
            nn.init.normal_(layer.embed.weight, std=0.02)

    def code_embs(self, level: int = 0) -> torch.Tensor:
        return self.layers[int(level)].embed.weight

    def assign_soft(self, residual: torch.Tensor, alpha: float, gumbel: bool,
                    level: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the level's assignment weights and codeword expectation."""
        centers = self.code_embs(level)
        distances = -torch.cdist(residual, centers).pow(2)
        if gumbel and self.training:
            weights = F.gumbel_softmax(distances, tau=float(alpha), hard=False)
        else:
            weights = F.softmax(distances / float(alpha), dim=-1)
        return weights, weights @ centers

    def soft_quantize(self, z: torch.Tensor, alpha: float,
                      gumbel: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Paper Eq. (soft_assign): residuals and the reconstructed latent."""
        residual = z
        reconstructed = torch.zeros_like(z)
        for level in range(self.levels):
            weights, contribution = self.assign_soft(residual, alpha, gumbel, level)
            residual = residual - contribution
            reconstructed = reconstructed + contribution
        return reconstructed, residual

    @torch.no_grad()
    def hard_quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference/export: level-wise hard ``argmin`` (paper Eq. hard_assign)."""
        residual = z
        tokens: list[torch.Tensor] = []
        for level in range(self.levels):
            centers = self.code_embs(level)
            codes = torch.cdist(residual, centers).pow(2).argmin(dim=-1)
            tokens.append(codes)
            residual = residual - centers[codes]
        return torch.stack(tokens, dim=1), residual

    @torch.no_grad()
    def init_codebook(self, z: torch.Tensor, seed: int = 42) -> None:
        from sklearn.cluster import KMeans

        z_cpu = z.detach().cpu()
        centers = KMeans(n_clusters=self.n_embed, n_init=10, random_state=seed).fit(
            z_cpu.numpy()).cluster_centers_
        self.code_embs(0).data.copy_(torch.from_numpy(centers).to(self.code_embs(0)))
        residual = z_cpu
        centers = torch.from_numpy(centers)
        self.code_embs(0).data.copy_(centers)
        for level in range(self.levels):
            if level == 0:
                current = centers
            else:
                current = torch.from_numpy(
                    KMeans(n_clusters=self.n_embed, n_init=10, random_state=seed).fit(
                        residual.numpy()).cluster_centers_)
                self.code_embs(level).data.copy_(current)
            codes = torch.cdist(residual, current).pow(2).argmin(dim=-1)
            residual = residual - current[codes]


class _LevelView:
    """Read-only level view so the shared diagnostics surface keeps working."""

    def __init__(self, quantizer: SimCITQuantizer, level: int) -> None:
        self._quantizer = quantizer
        self.level = int(level)
        self.n_embed = quantizer.n_embed

    def get_code_embs(self) -> torch.Tensor:
        return self._quantizer.code_embs(self.level)


class _QuantizerView:
    def __init__(self, quantizer: SimCITQuantizer) -> None:
        self.vq_layers = [_LevelView(quantizer, level)
                          for level in range(quantizer.levels)]


class SimCIT(nn.Module):
    """MLP encoder + projection head + shared residual codebook; no decoder."""

    def __init__(self, config: Any, *, in_dim: int) -> None:
        super().__init__()
        hidden = [int(size) for size in config.hidden_sizes]
        projection = [int(size) for size in config.projection_hidden]
        self.encoder = _mlp([int(in_dim), *hidden, int(config.codebook_dim)])
        self.projection = _mlp([int(config.codebook_dim), *projection,
                                int(config.codebook_dim)])
        self.quantizer = SimCITQuantizer(
            int(config.codebook_num), int(config.codebook_size), int(config.codebook_dim))
        # Same attribute name as the RQ-VAE arms: diagnostics/tests expect rq.
        self.rq = _QuantizerView(self.quantizer)
        self.tau = float(config.tau)
        self.alpha_init = float(config.alpha_init)
        self.alpha_final = float(config.alpha_final)
        # The frozen Sentence-T5 encoder latent has std ~7e-3, so squared
        # distances are ~3e-3 and softmax(d/alpha) is uniform at alpha=0.2.
        # Feature standardisation is a relaxable input-normalisation coupling
        # (ACCEPTANCE alignment_policy) and is stored in the checkpoint.
        self.register_buffer("z_mean", torch.zeros(int(config.codebook_dim)))
        self.register_buffer("z_std", torch.ones(int(config.codebook_dim)))

    def alpha_at(self, step: int, total_steps: int) -> float:
        if total_steps <= 1:
            return self.alpha_final
        ratio = min(1.0, max(0.0, float(step) / float(total_steps - 1)))
        return max(self.alpha_final,
                   self.alpha_init * (self.alpha_final / self.alpha_init) ** ratio)

    @torch.no_grad()
    def set_input_scale(self, embeddings: torch.Tensor) -> None:
        raw = self.encoder(embeddings)
        self.z_mean.copy_(raw.mean(dim=0))
        self.z_std.copy_(raw.std(dim=0, unbiased=False).clamp_min(1e-6))

    def encode(self, embeddings: torch.Tensor) -> torch.Tensor:
        raw = self.encoder(embeddings)
        return (raw - self.z_mean) / self.z_std

    def reconstruct(self, embeddings: torch.Tensor, alpha: float,
                    gumbel: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(embeddings)
        reconstructed, _ = self.quantizer.soft_quantize(z, alpha, gumbel=gumbel)
        return z, reconstructed

    def forward(self, embeddings: torch.Tensor, alpha: float,
                gumbel: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(contrastive_loss, h, h_hat)`` on the real forward path."""
        z = self.encode(embeddings)
        z_hat, _ = self.quantizer.soft_quantize(z, alpha, gumbel=gumbel)
        h = self.projection(z)
        h_hat = self.projection(z_hat)
        return nt_xent(h_hat, h, self.tau), h, h_hat

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *,
                    infer_use_sk: bool = False) -> torch.Tensor:
        tokens, _ = self.quantizer.hard_quantize(self.encode(embeddings))
        return tokens

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor, seed: int = 42) -> None:
        self.quantizer.init_codebook(self.encode(embeddings), seed=seed)


def nt_xent(anchors: torch.Tensor, positives: torch.Tensor, tau: float) -> torch.Tensor:
    """NT-Xent with the batch's positives as the only positives.

    ``-mean_i log exp(anchor_i . positive_i / tau) /
    sum_j exp(anchor_i . positive_j / tau)``; the paper's Eq. (loss) uses the
    raw dot product, so no L2 normalisation is applied.
    """
    logits = anchors @ positives.t() / float(tau)
    labels = torch.arange(anchors.shape[0], device=anchors.device)
    return F.cross_entropy(logits, labels)
