"""MME-SID (MM-RQ-VAE) mechanism: MK-MMD, dual-branch RQ and InfoNCE.

Paper: arXiv:2509.02017v1, ``reprodce_data/md/19_MME-SID.md``.
Reference: ``reprodce_data/code/MME-SID/MM-RQ-VAE/rqvae_mm.py`` and
``vq_mm.py`` at commit 691b4604d548be8de4ce6f98626ce62a58480591.

The issue has no image modality.  The two branches are therefore:

* main: Stage-1 semantic embedding (``sentence_t5.npy``);
* auxiliary: the frozen 64-d collaborative feature
  ``results/research/issue354/collab_354.npz``.

Both branches use the frozen RQ-VAE path (Euclidean residual quantisation,
K-Means initialisation, Sinkhorn on the last level during training, hard argmin
at inference).  The paper's MMD reconstruction term is implemented with the
same single Gaussian kernel and the same MK-MMD estimator as tllib; InfoNCE is
the same normalised cosine/temperature objective used by the ``info_nce``
package.  No image branch is fabricated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Paper / official-code constants.  These are mechanism constants, not tuning
# knobs: the issue fixes them and the frozen config supplies the rest.
# The official launch script (MM-RQ-VAE/train_tokenizer_MM.sh) passes
# ``--recon 3`` and leaves ``--align 0.01`` / ``--quant_loss_weight 1.0`` at
# their argparse defaults; ``align`` is also wired into the RQ commitment as
# ``mu`` (config BETA), while the paper appendix prints alpha=1, beta=1e-3 and
# gamma=1.  Issue #819 asks for the author-code path, so these are the code
# values and the paper/code gap is recorded in the alignment evidence.
RECON_WEIGHT = 3.0
QUANT_LOSS_WEIGHT = 1.0
ALIGN_WEIGHT = 0.01
MMD_ALPHA = 0.5
INFONCE_TEMPERATURE = 0.1
COLLAB_PATH = "results/research/issue354/collab_354.npz"
COLLAB_DIM = 64


class GaussianKernel(nn.Module):
    """tllib ``GaussianKernel(alpha=...)`` with running sigma.

    tllib computes ``sigma^2 = alpha * mean_{i,j} ||x_i-x_j||^2`` from the
    *detached* pairwise distances on every call.  The same module is reused for
    the semantic and collaborative reconstruction terms, so the second call
    updates sigma from the second pair of tensors.
    """

    def __init__(self, alpha: float = MMD_ALPHA) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.sigma_square: torch.Tensor | None = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # ``cdist(...).pow(2)`` is algebraically the same as tllib's broadcast
        # ``((X[:,None]-X[None,:])**2).sum(-1)`` but avoids materialising the
        # (2B, 2B, D) intermediate for the frozen 4096-item batch.
        l2_distance_square = torch.cdist(features, features).pow(2)
        self.sigma_square = self.alpha * torch.mean(l2_distance_square.detach())
        if not bool(self.sigma_square > 0):
            raise ValueError("GaussianKernel received a zero pairwise-distance distribution")
        return torch.exp(-l2_distance_square / (2 * self.sigma_square))


def _index_matrix(batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """tllib's non-linear MK-MMD index matrix, written blockwise.

    The loop version in tllib assigns exactly these values; this form keeps the
    same arithmetic but avoids O(B^2) Python iterations at batch 4096.
    """
    if batch_size < 2:
        raise ValueError("MK-MMD needs at least two samples")
    normaliser = float(batch_size * (batch_size - 1))
    block = torch.full((batch_size, batch_size), 1.0 / normaliser,
                       device=device, dtype=dtype)
    block.fill_diagonal_(0.0)
    cross = torch.full((batch_size, batch_size), -1.0 / float(batch_size * batch_size),
                       device=device, dtype=dtype)
    return torch.cat([
        torch.cat([block, cross], dim=1),
        torch.cat([cross, block], dim=1),
    ], dim=0)


class MultipleKernelMaximumMeanDiscrepancy(nn.Module):
    """tllib ``MultipleKernelMaximumMeanDiscrepancy`` for one or more kernels."""

    def __init__(self, kernels: Iterable[nn.Module]) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(list(kernels))
        if not self.kernels:
            raise ValueError("MK-MMD needs at least one kernel")

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if source.shape != target.shape:
            raise ValueError("MK-MMD source and target must have the same shape")
        batch_size = int(source.shape[0])
        features = torch.cat([source, target], dim=0)
        kernel_matrix = sum(kernel(features) for kernel in self.kernels)
        index = _index_matrix(batch_size, source.device, kernel_matrix.dtype)
        return (kernel_matrix * index).sum() + 2.0 / float(batch_size - 1)


def info_nce(query: torch.Tensor, positive_key: torch.Tensor,
             temperature: float = INFONCE_TEMPERATURE) -> torch.Tensor:
    """``info_nce.InfoNCE()`` with the package's default in-batch negatives."""
    if query.shape != positive_key.shape:
        raise ValueError("InfoNCE query and positive key must have the same shape")
    if query.dim() != 2:
        raise ValueError("InfoNCE expects (batch, dim) tensors")
    query = F.normalize(query, dim=-1)
    positive_key = F.normalize(positive_key, dim=-1)
    logits = query @ positive_key.t()
    labels = torch.arange(query.shape[0], device=query.device)
    return F.cross_entropy(logits / float(temperature), labels)


class MMELoss(nn.Module):
    """Total MM-RQ-VAE objective for the two available modalities."""

    def __init__(self) -> None:
        super().__init__()
        self.mkmmd = MultipleKernelMaximumMeanDiscrepancy([GaussianKernel(MMD_ALPHA)])

    def forward(
        self,
        main_out: torch.Tensor,
        collab_out: torch.Tensor,
        main_input: torch.Tensor,
        collab_input: torch.Tensor,
        main_rq_loss: torch.Tensor,
        collab_rq_loss: torch.Tensor,
        main_quantized: torch.Tensor,
        collab_quantized: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        main_mmd = self.mkmmd(main_out, main_input)
        collab_mmd = self.mkmmd(collab_out, collab_input)
        recon = main_mmd + collab_mmd
        quant = main_rq_loss + collab_rq_loss
        align = info_nce(main_quantized, collab_quantized)
        total = (
            RECON_WEIGHT * recon
            + QUANT_LOSS_WEIGHT * quant
            + ALIGN_WEIGHT * align
        )
        # The audit differentiates the *weighted* addends that actually enter
        # the total, so the reported shares are comparable with ||grad total||.
        terms = {
            "recon": RECON_WEIGHT * recon,
            "main_mmd": RECON_WEIGHT * main_mmd,
            "collab_mmd": RECON_WEIGHT * collab_mmd,
            "quant": QUANT_LOSS_WEIGHT * quant,
            "align": ALIGN_WEIGHT * align,
            "total": total,
        }
        return total, {
            "recon": float(recon.detach()),
            "main_mmd": float(main_mmd.detach()),
            "collab_mmd": float(collab_mmd.detach()),
            "quant": float(quant.detach()),
            "align": float(align.detach()),
            "total": float(total.detach()),
        }, terms

    @staticmethod
    def identity() -> dict[str, object]:
        return {
            "paper": "arXiv:2509.02017v1",
            "official_repo": "Applied-Machine-Learning-Lab/MME-SID",
            "official_commit": "691b4604d548be8de4ce6f98626ce62a58480591",
            "recon_weight": RECON_WEIGHT,
            "quant_loss_weight": QUANT_LOSS_WEIGHT,
            "align_weight": ALIGN_WEIGHT,
            "mmd_alpha": MMD_ALPHA,
            "infonce_temperature": INFONCE_TEMPERATURE,
            "collab": COLLAB_PATH,
            "modalities": ["sentence_t5", "frozen_collab_64d"],
        }


def load_collab(path: Path) -> torch.Tensor:
    data = np.load(path)
    if "z" not in data:
        raise ValueError("collaborative feature file has no 'z' array: " + str(path))
    z = np.asarray(data["z"], dtype=np.float32)
    if z.ndim != 2 or z.shape[1] != COLLAB_DIM:
        raise ValueError("collaborative features must be (N, %d), got %r" % (COLLAB_DIM, z.shape))
    if not np.isfinite(z).all():
        raise ValueError("collaborative features contain non-finite values")
    return torch.from_numpy(z)


def overlap_rate(
    codebook: torch.Tensor, prior: torch.Tensor, sigma2: float
) -> torch.Tensor:
    """Codebook overlap O_pi = sum_ij pi_i pi_j exp(-||c_i-c_j||^2/(4 sigma^2)).

    Same project-wide diagnostic definition used by the DRQ-family evidence;
    the MME-SID paper does not define a codebook-overlap metric, so the
    sentinel records the definition and sigma2 explicitly.
    """
    centers = codebook.detach().to("cpu").double()
    probabilities = prior.detach().to("cpu").double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-distances / (4.0 * float(sigma2)))
    return (probabilities[:, None] * probabilities[None, :] * kernel).sum()


def effective_codebook_size(
    codebook: torch.Tensor, prior: torch.Tensor, sigma2: float
) -> torch.Tensor:
    """K_eff = 1 / O_pi."""
    return 1.0 / overlap_rate(codebook, prior, sigma2)


def codebook_diagnostics(
    tokens: torch.Tensor,
    codebooks: Iterable[torch.Tensor],
    sigma2: float = 1.0,
) -> dict:
    """Per-level occupancy, perplexity and O_pi / K_eff for the sentinel."""
    if tokens.dim() != 2:
        raise ValueError("tokens must be a (items, levels) integer matrix")
    codebooks = list(codebooks)
    if tokens.shape[1] != len(codebooks):
        raise ValueError("one codebook per token level is required")
    levels = []
    for level, codebook in enumerate(codebooks):
        row = tokens[:, level].detach().to("cpu")
        if row.numel() == 0:
            raise ValueError("codebook diagnostics need at least one token")
        counts = torch.bincount(row, minlength=int(codebook.shape[0])).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        overlap = overlap_rate(codebook, prior, sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": float(overlap),
            "K_eff": float(effective_codebook_size(codebook, prior, sigma2)),
        })
    return {"sigma2": float(sigma2), "levels": levels}

