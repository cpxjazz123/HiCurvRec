"""AdaSID (arXiv:2604.23522v1) on the frozen TIGER RQ-VAE path.

Paper equations implemented here:
  * overlap depth ``o_ij = sum_l I[s_i^l == s_j^l]`` and candidate set
    ``P = {(i,j) | i != j, o_ij > 0}``;
  * cosine distance / similarity on the encoder representation and the base
    hinge ``ell_ij = max(0, m_ij - d_ij)``;
  * semantic-adaptive relaxation ``g_ij = I[sim_ij >= eta[o_ij]]``;
  * layer-wise collision signature ``kappa_ij`` and local load
    ``c_ij = sum_{(u,v) in P} I[kappa_uv == kappa_ij]``;
  * bounded monotone strengthening ``a_ij = a(c_ij)`` and
    ``L_col^ada = sum_P a_ij (1-g_ij) ell_ij``;
  * progress weights ``lambda_col(tau) = 1 - (1-lambda_col_min) tau`` and
    ``lambda_cf(tau) = lambda_cf_max tau``;
  * InfoNCE ``L_cf`` on the quantised representation against the frozen
    collaboration teacher.

The paper's implementation paragraph is truncated in the arXiv source at the
candidate values; the operational constants below are the documented choices
from that paragraph / the cited prior overlap regularizer.  They are not tuned
against any metric.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Paper candidate vector: eta_1 <= eta_2 <= eta_3.
ETA = (0.18, 0.24, 0.30)
# Paper says m_ij is determined by overlap type/severity but does not print the
# values.  The cited overlap-aware regularizer uses full/partial margins 0.8/0.5.
MARGIN_FULL = 0.8
MARGIN_PARTIAL = 0.5
# Bounded monotone load scaling.  f_max is one of the paper's candidates
# {2.0, 3.0}; d_max is the expected number of items sharing a first-level code
# at the frozen global batch size (4096 / 256 = 16), so c/d_max is an
# interpretable load ratio rather than a free scale.
F_MIN = 1.0
F_MAX = 2.0
D_MAX = 16.0
ALPHA = 1.0
# Paper implementation details: lambda_col_min in {0.05, 0.02} and
# lambda_cf_max in {0.25, 0.35}; the exact validation choice is not printed.
# The recorded values are the first candidate of each pair (0.05, 0.25); the
# previous 0.1 / 0.1 were outside the paper's grid.
LAMBDA_COL_MIN = 0.05
LAMBDA_CF_MAX = 0.25
# T_start/T_end are step indices.  The paper's candidate grids are for much
# longer budgets; the trainer scales the schedule to its actual step budget.
# A one-based step index starts at 1, so tau is exactly 0 in the first epoch
# and exactly 1 in the final epoch.
T_START = 1.0

COLLAB = "results/research/issue354/collab_354.npz"
PROJECTION_SEED = 42


def overlap_depth(sids: torch.Tensor) -> torch.Tensor:
    """``o_ij = sum_l I[s_i^l == s_j^l]`` for every pair in the batch."""
    if sids.ndim != 2:
        raise ValueError("sids must be (batch, levels)")
    return (sids[:, None, :] == sids[None, :, :]).sum(-1)


def candidate_pairs(sids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the paper's unordered candidate pairs and their overlap depths.

    Only ``i < j`` is returned; the collision term sums over unordered pairs.
    """
    depth = overlap_depth(sids)
    eye = torch.eye(depth.shape[0], dtype=torch.bool, device=sids.device)
    mask = (depth > 0) & ~eye
    mask = torch.triu(mask, diagonal=1)
    idx = mask.nonzero(as_tuple=False)
    return idx, depth


def _normalized(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z, dim=-1)


def base_penalty(sim: torch.Tensor, depth: torch.Tensor, levels: int) -> torch.Tensor:
    """``ell_ij = max(0, m_ij - (1-sim_ij))`` with full/partial margins."""
    margin = torch.where(
        depth == levels,
        torch.full_like(sim, MARGIN_FULL),
        torch.full_like(sim, MARGIN_PARTIAL),
    )
    return F.relu(margin - (1.0 - sim))


def semantic_gate(sim: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """``g_ij = I[sim_ij >= eta_{o_ij}]``; depth is in 1..L on candidates."""
    if depth.numel() and (depth.min() < 1 or depth.max() > len(ETA)):
        raise ValueError("candidate overlap depth must be in 1..len(ETA)")
    eta = torch.tensor(ETA, dtype=sim.dtype, device=sim.device)
    return sim >= eta[depth.long() - 1]


def signature_keys(kappa: torch.Tensor) -> torch.Tensor:
    """Encode each boolean layer-wise signature as a unique integer."""
    if kappa.ndim != 2:
        raise ValueError("kappa must be (pairs, levels)")
    weights = 1 << torch.arange(kappa.shape[1], device=kappa.device, dtype=torch.long)
    return (kappa.long() * weights).sum(-1)


def local_load(kappa: torch.Tensor) -> torch.Tensor:
    """``c_ij`` = number of candidate pairs with the same collision signature."""
    keys = signature_keys(kappa)
    _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    return counts[inverse].to(torch.float32)


def strengthen(load: torch.Tensor) -> torch.Tensor:
    """Bounded monotone ``a_ij = f_min + (f_max-f_min)(1-exp(-alpha c/d_max))``."""
    return F_MIN + (F_MAX - F_MIN) * (1.0 - torch.exp(-ALPHA * load / D_MAX))


def progress(step: int | float, total_steps: int | float) -> float:
    """Budget-scaled paper progress ``tau``; clipped into [0,1]."""
    span = max(float(total_steps) - T_START, 1.0)
    return float(min(max((float(step) - T_START) / span, 0.0), 1.0))


def lambda_col(tau: float) -> float:
    return 1.0 - (1.0 - LAMBDA_COL_MIN) * float(tau)


def lambda_cf(tau: float) -> float:
    return LAMBDA_CF_MAX * float(tau)


def collision_loss(
    z: torch.Tensor,
    sids: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute ``L_col^ada`` and diagnostics on this micro-batch.

    The paper writes an unnormalised sum over P.  We divide that sum by the
    batch size N, so the collision term has the same per-item scale as the
    reconstruction / quantisation terms and cannot grow with the number of
    colliding pairs.  The pairwise relative weighting is unchanged.
    """
    idx, depth = candidate_pairs(sids)
    if idx.numel() == 0:
        return z.sum() * 0.0, {
            "pairs": 0.0,
            "g_mean": 0.0,
            "a_mean": 0.0,
            "l_col": 0.0,
        }
    rows, cols = idx[:, 0], idx[:, 1]
    zi, zj = z[rows], z[cols]
    sim = (_normalized(zi) * _normalized(zj)).sum(-1)
    pair_depth = depth[rows, cols]
    ell = base_penalty(sim, pair_depth, sids.shape[1])
    gate = semantic_gate(sim, pair_depth)
    kappa = sids[rows] == sids[cols]
    load = local_load(kappa)
    a = strengthen(load)
    raw = a * (~gate).to(z.dtype) * ell
    loss = raw.sum() / z.shape[0]
    return loss, {
        "pairs": float(idx.shape[0]),
        "g_mean": float(gate.float().mean().detach()),
        "a_mean": float(a.detach().mean()),
        "l_col": float(loss.detach()),
    }


def info_nce(quantized: torch.Tensor, teacher: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    """InfoNCE on the quantised representation with the frozen teacher rows.

    ``projection`` has orthonormal columns (d_teacher x d_quantized), so it is a
    fixed dimension adaptation, not a trainable head.  Logits are raw inner
    products, matching the existing frozen-teacher implementation.
    """
    if teacher.shape[0] != quantized.shape[0]:
        raise ValueError("teacher and quantized rows must align")
    p = quantized @ projection.t()
    logits = p @ teacher.t()
    labels = torch.arange(quantized.shape[0], device=quantized.device)
    return F.cross_entropy(logits, labels)


def overlap_rate(
    codebook: torch.Tensor, prior: torch.Tensor, sigma2: float
) -> torch.Tensor:
    """Codebook overlap O_pi = sum_ij pi_i pi_j exp(-||c_i-c_j||^2/(4 sigma^2)).

    Same project-wide diagnostic definition used by the DRQ-family evidence;
    AdaSID does not define a codebook-overlap metric, so the sentinel records
    the definition and sigma2 explicitly.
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
    codebooks,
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


class AdaSID:
    """Fixed teacher + projection and the AdaSID auxiliary loss."""

    def __init__(self, repo_root: Path, device: torch.device) -> None:
        self.repo_root = Path(repo_root)
        self.device = device
        data = np.load(self.repo_root / COLLAB)
        self.collab = torch.from_numpy(data["z"].astype(np.float32)).to(device)
        gen = torch.Generator().manual_seed(PROJECTION_SEED)
        basis = torch.randn(self.collab.shape[1], 32, generator=gen)
        q, _ = torch.linalg.qr(basis)
        self.projection = q.to(device)
        self.last: dict[str, float] = {}

    def loss(
        self,
        z: torch.Tensor,
        sids: torch.Tensor,
        quantized: torch.Tensor,
        item_ids: torch.Tensor,
        tau: float,
    ) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        l_col, stats = collision_loss(z, sids)
        teacher = self.collab[item_ids.to(self.device, dtype=torch.long)]
        l_cf = info_nce(quantized, teacher, self.projection)
        w_col = lambda_col(tau)
        w_cf = lambda_cf(tau)
        terms = {"collision": w_col * l_col, "cf": w_cf * l_cf}
        total = terms["collision"] + terms["cf"]
        stats = {
            **stats,
            "l_cf": float(l_cf.detach()),
            "lambda_col": w_col,
            "lambda_cf": w_cf,
            "tau": float(tau),
        }
        self.last = stats
        return total, stats, terms

    def identity(self) -> dict[str, object]:
        return {
            "paper": "arXiv:2604.23522v1",
            "eta": list(ETA),
            "margin_full": MARGIN_FULL,
            "margin_partial": MARGIN_PARTIAL,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "d_max": D_MAX,
            "alpha": ALPHA,
            "lambda_col_min": LAMBDA_COL_MIN,
            "lambda_cf_max": LAMBDA_CF_MAX,
            "t_start": T_START,
            "collab": COLLAB,
            "projection_seed": PROJECTION_SEED,
            "collision_reduction": "sum over unordered P divided by batch size N",
        }
