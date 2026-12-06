"""Structure Diffusion Quantization (SDQ-VAE) mechanism.

Reference: `reprodce_data/code/SDQ/quantizer.py` @ 7c1eff47.  The graph
diffusion, coarse-to-fine residual cycle, cumulative-estimate loss and Sinkhorn
last-level selection follow the author implementation.  The candidate uses an
explicit symmetric-normalised local k-NN subgraph and torchdiffeq's dopri5
integrator; no test-split interaction is read.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import subgraph
from torchdiffeq import odeint


def _normalise_edges(edge_index, edge_weight, num_nodes):
    row, col = edge_index
    deg = torch.zeros(num_nodes, dtype=edge_weight.dtype, device=edge_weight.device)
    deg.index_add_(0, row, edge_weight)
    inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)
    return edge_index, edge_weight * inv_sqrt[row] * inv_sqrt[col]


def build_knn_graph(features: torch.Tensor, k: int = 5):
    """Symmetric k-NN graph with self loops, from frozen Stage-1 features."""
    x = F.normalize(features.detach().float(), dim=-1)
    sim = x @ x.t()
    sim.fill_diagonal_(-10.0)
    values, indices = sim.topk(min(k + 1, sim.shape[1] - 1), dim=-1)
    rows = torch.arange(x.shape[0], device=x.device).unsqueeze(1).expand_as(indices)
    src = rows.reshape(-1)
    dst = indices.reshape(-1)
    # Symmetric closure; duplicate edges are harmless after normalisation.
    edge_index = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    # Self loops, as the author's add_remaining_self_loops(fill_value=1).
    loop = torch.arange(x.shape[0], device=x.device)
    edge_index = torch.cat([edge_index, torch.stack([loop, loop])], dim=1)
    edge_weight = torch.ones(edge_index.shape[1], dtype=x.dtype, device=x.device)
    return edge_index.to("cpu"), edge_weight.to("cpu")


def center_distance_for_constraint(distances: torch.Tensor) -> torch.Tensor:
    middle = (distances.max() + distances.min()) / 2
    amplitude = distances.max() - middle + 1e-5
    if not bool(amplitude > 0):
        raise ValueError("cannot center a constant distance matrix")
    return (distances - middle) / amplitude


@torch.no_grad()
def sinkhorn_algorithm(distances: torch.Tensor, epsilon: float, iterations: int) -> torch.Tensor:
    dtype = distances.dtype
    dtype_distances = center_distance_for_constraint(distances).double()
    q = torch.exp(-dtype_distances / epsilon)
    batch, codes = q.shape
    q /= q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    for _ in range(int(iterations)):
        q /= q.sum(dim=1, keepdim=True)
        q /= batch
        q /= q.sum(dim=0, keepdim=True)
        q /= codes
    q *= batch
    return q.to(dtype)


class SDQCodeBook(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)


class SDQQuantizer(nn.Module):
    def __init__(self, codebook_sizes, dim: int, features: torch.Tensor,
                 beta: float = 0.25, sk_epsilons: Optional[list] = None,
                 sk_iters: int = 50, knn_topk: int = 5,
                 solver: str = "dopri5"):
        super().__init__()
        self.dim = int(dim)
        self.beta = float(beta)
        self.solver = str(solver)
        self.knn_topk = int(knn_topk)
        self.codebooks = nn.ModuleList([
            SDQCodeBook(int(size), self.dim) for size in codebook_sizes
        ])
        self.sk_epsilons = list(sk_epsilons or [0.0] * len(codebook_sizes))
        self.sk_iters = int(sk_iters)
        edge_index, edge_weight = build_knn_graph(features, self.knn_topk)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_weight", edge_weight)
        self._local_edge_index = None
        self._local_edge_weight = None

    def reset_local_graph(self, nodes: torch.Tensor) -> None:
        nodes = nodes.detach().to("cpu").long()
        local_index, local_weight = subgraph(
            nodes, self.edge_index.detach().cpu(), self.edge_weight.detach().cpu(),
            relabel_nodes=True)
        self._local_edge_index = local_index
        _, self._local_edge_weight = _normalise_edges(
            local_index, local_weight, len(nodes))

    def _edges(self, x: torch.Tensor):
        if self._local_edge_index is None:
            raise RuntimeError("reset_local_graph must be called before the diffusion solve")
        return (self._local_edge_index.to(x.device),
                self._local_edge_weight.to(x.device))

    def diffusion_kernel(self, t: float, x: torch.Tensor) -> torch.Tensor:
        edge_index, weight = self._edges(x)
        dst, src = edge_index[0], edge_index[1]
        z = torch.zeros_like(x)
        z.index_add_(0, dst, x[src] * weight.unsqueeze(1))
        return z - x

    def solve(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t[0] == t[1]:
            return x
        return odeint(self.diffusion_kernel, x, t, method=self.solver)[1]

    def commit(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(x, y.detach(), reduction="sum") / x.size(0)

    def match(self, r: torch.Tensor, level: int):
        codebook = self.codebooks[level].weight
        distances = torch.cdist(r, codebook)
        if (self.training and level == len(self.codebooks) - 1
                and self.sk_epsilons[level] > 0.0):
            distances = -sinkhorn_algorithm(
                distances, self.sk_epsilons[level], self.sk_iters)
        ids = torch.argmin(distances, dim=-1)
        return ids, codebook[ids]

    def forward(self, z: torch.Tensor, item_ids: torch.Tensor):
        self.reset_local_graph(item_ids)
        loss = z.new_zeros(())
        ids = []
        z_res = z
        z_hat = torch.zeros_like(z)
        levels = len(self.codebooks)
        total_unused = 0
        for level in range(levels):
            conved = self.solve(
                z_res, torch.tensor([0.0, levels - level - 1], device=z.device))
            ids_, code = self.match(conved, level)
            deconved = self.solve(
                code, torch.tensor([levels - level - 1, 0.0], device=z.device))
            z_hat = z_hat + deconved
            loss = loss + self.commit(z_hat, z) + self.commit(z, z_hat) * self.beta
            z_res = z_res - deconved
            ids.append(ids_)
            total_unused += int((torch.bincount(
                ids_, minlength=self.codebooks[level].num_embeddings) == 0).sum())
        return z + (z_hat - z).detach(), loss / levels, total_unused, torch.stack(ids, dim=-1)

    @torch.no_grad()
    def get_indices(self, z: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        _, _, _, ids = self.forward(z, item_ids)
        return ids

    @torch.no_grad()
    def init_codebook(self, z: torch.Tensor, item_ids: torch.Tensor) -> None:
        # Author trainable path: k-means initialise each codebook on the
        # corresponding diffused residual.  This is initialisation only; the
        # forward, loss and SID paths above are unchanged.
        from sklearn.cluster import KMeans

        self.reset_local_graph(item_ids)
        residual = z.detach()
        levels = len(self.codebooks)
        for level, codebook in enumerate(self.codebooks):
            conved = self.solve(
                residual, torch.tensor([0.0, levels - level - 1], device=z.device))
            centers = KMeans(
                n_clusters=codebook.num_embeddings, n_init=10, random_state=42
            ).fit(conved.detach().cpu().numpy()).cluster_centers_
            codebook.weight.data.copy_(
                torch.as_tensor(centers, dtype=z.dtype, device=z.device))
            code = codebook.weight[
                torch.cdist(conved, codebook.weight).argmin(dim=-1)]
            residual = residual - self.solve(
                code, torch.tensor([levels - level - 1, 0.0], device=z.device))
