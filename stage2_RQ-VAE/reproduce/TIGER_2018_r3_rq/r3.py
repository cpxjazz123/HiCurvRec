"""R3-VAE (arXiv:2604.11440v3): reference projection, dot-product rating, SC/PD.

Paper Sec. 3:
  alpha = <x,r>/||r||^2,  e0 = x - alpha r
  s_k   = <e,c_k>/(||e|| ||c_k||),  w = softmax_k(s_k)
  e_hat = sum_k w_k c_k,  e_l = e_{l-1} - e_hat
  SID   = [argmax_k w_k] per level
  L     = ||x - (alpha r + sum_l e_hat_l)||^2 + lambda L_metric
  L_metric = -SC + PD, lambda = 0.01 (paper Sec. 4.2).

The candidate applies the reference projection in the tokenizer latent space
(z, 32-d) instead of the raw 768-d embedding; this is a dimension adaptation
of the same equations.  The paper does not define the preference vector p used
by PD; the candidate uses the input item embedding as p (recorded adaptation).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

LAMBDA_METRIC = 0.01
#: Repository baseline for the number of weighted codewords in Eq. (5).
TOP_K = 4


def reconstruction_loss(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Eq. (11): per-item squared L2 norm, averaged over items only.

    The paper's display equation writes the squared norm; its prose calls it
    MSE.  Summing the last dimension and then averaging over items follows the
    equation without the extra 1/D factor introduced by F.mse_loss.
    """
    return (reconstructed - target).square().sum(dim=-1).mean()


def mix_topk(weights: torch.Tensor, codes: torch.Tensor,
             top_k: int = TOP_K) -> torch.Tensor:
    """Eq. (5): mix the K largest softmax weights with their original values.

    The softmax denominator still spans all M codewords.  Only the selected K
    rows enter the vector sum; discarded rows keep their denominator gradient.
    """
    k = min(int(top_k), int(codes.shape[0]))
    top_weights, top_indices = torch.topk(weights, k, dim=-1)
    return (top_weights.unsqueeze(-1) * codes[top_indices]).sum(dim=1)


def reference_projection(z: torch.Tensor, ref: torch.Tensor):
    """alpha = <z,r>/||r||^2 and e0 = z - alpha r (paper Sec. 3.1)."""
    denom = ref.pow(2).sum().clamp_min(1e-12)
    alpha = (z * ref).sum(-1, keepdim=True) / denom
    base = alpha * ref.unsqueeze(0)
    return alpha, z - base, base


def rating_weights(residual: torch.Tensor, codes: torch.Tensor):
    """Normalised dot-product rating s_k and the full-codebook softmax w_k."""
    e = F.normalize(residual, dim=-1)
    c = F.normalize(codes, dim=-1)
    scores = e @ c.t()
    return scores, torch.softmax(scores, dim=-1)


def _cluster_masks(cluster: torch.Tensor) -> list[torch.Tensor]:
    """Boolean masks for one-code legacy or full multi-code SID tuples."""
    if cluster.dim() == 1:
        return [cluster == value for value in torch.unique(cluster).tolist()]
    if cluster.dim() != 2:
        raise ValueError("cluster key must be a 1-D code or a 2-D SID tuple table")
    return [((cluster == value).all(dim=1)) for value in torch.unique(cluster, dim=0)]


def semantic_cohesion(q: torch.Tensor, cluster: torch.Tensor) -> torch.Tensor:
    """Eq. (9): mean over clusters of the mean pairwise cosine of q."""
    total = q.new_zeros(())
    used = 0
    for members in _cluster_masks(cluster):
        count = int(members.sum())
        if count < 2:
            continue
        block = F.normalize(q[members], dim=-1)
        sim = block @ block.t()
        total = total + (sim.sum() - sim.diag().sum()) / (count * count - count)
        used += 1
    return total / used if used else q.new_zeros(())


def preference_discrimination(p: torch.Tensor, cluster: torch.Tensor) -> torch.Tensor:
    """Eq. (10): log of the mean exponential cosine distance between cluster centroids."""
    centroids = []
    for members in _cluster_masks(cluster):
        if int(members.sum()) == 0:
            continue
        centroids.append(F.normalize(p[members].mean(0), dim=-1))
    if len(centroids) < 2:
        return p.new_zeros(())
    c = torch.stack(centroids)
    sim = c @ c.t()
    iu = torch.triu_indices(len(centroids), len(centroids), offset=1)
    values = torch.exp(-2.0 * (1.0 - sim[iu[0], iu[1]]))
    return torch.log(values.mean().clamp_min(1e-12))


def metric_losses(q: torch.Tensor, p: torch.Tensor, cluster: torch.Tensor) -> torch.Tensor:
    """L_metric = -SC + PD (paper Eq. 11)."""
    return -semantic_cohesion(q, cluster) + preference_discrimination(p, cluster)
