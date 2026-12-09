"""GrIS graph-aware RQ-GAE operators (arXiv:2610.01533v1, Issue #969).

The graph part is exactly the paper's:
* adjacent co-occurrence edges from the training sequences, edge weight = count;
* APPNP ``H <- (1-alpha) A_hat H + alpha H0`` with ``alpha=0.1``, ``K=10`` and
  the PyG ``gcn_norm`` normalized adjacency (self loops, symmetric D^-1/2);
* subsampled graph reconstruction loss with normalized quantized latents,
  ``tau=0.1`` and the first ``num_anchors`` batch items as candidates.

The RQ core is untouched; ``L = L_RQ + beta * L_graph`` with ``beta=0.001``.
"""
from __future__ import annotations

from collections import defaultdict

import json

import numpy as np
import torch
import torch.nn.functional as F


def load_behavior_graph(repo_root) -> dict:
    """The registered 2018 behaviour graph (no self-built topology)."""
    from pathlib import Path
    import hashlib
    import scipy.sparse as sp

    root = Path(repo_root)
    base = root / "assets" / "behavior_graph_2018"
    with np.load(base / "undirected.npz", allow_pickle=True) as data:
        matrix = sp.csr_matrix((data["data"], data["indices"], data["indptr"]),
                               shape=tuple(data["shape"]))
    matrix = matrix.tocoo()
    src = torch.from_numpy(matrix.row.astype(np.int64))
    dst = torch.from_numpy(matrix.col.astype(np.int64))
    weight = torch.from_numpy(matrix.data.astype(np.float32))
    metadata = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((base / "undirected.npz").read_bytes()).hexdigest()
    return {"src": src, "dst": dst, "weight": weight,
            "nodes": int(matrix.shape[0]),
            "undirected_edges": int(metadata["edges_undirected"]),
            "directed_edges": int(len(src)),
            "total_weight": float(weight.sum()),
            "asset": str((base / "undirected.npz").relative_to(root)),
            "asset_sha256": digest,
            "metadata": metadata}


def build_item_graph(sequences, num_items: int):
    """Undirected adjacent co-occurrence graph from training sequences."""
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for sequence in sequences:
        items = [int(value) for value in sequence]
        for left, right in zip(items, items[1:]):
            if left == right or left < 0 or right < 0:
                continue
            if left >= num_items or right >= num_items:
                raise ValueError("sequence item id outside the embedding table")
            key = (left, right) if left < right else (right, left)
            counts[key] += 1
    if counts:
        keys = np.fromiter((key[0] for key in counts), dtype=np.int64)
        values = np.fromiter((key[1] for key in counts), dtype=np.int64)
        weights = np.fromiter(counts.values(), dtype=np.float32)
        src = np.concatenate([keys, values])
        dst = np.concatenate([values, keys])
        weight = np.concatenate([weights, weights])
    else:
        src = np.zeros(0, dtype=np.int64)
        dst = np.zeros(0, dtype=np.int64)
        weight = np.zeros(0, dtype=np.float32)
    return {
        "src": torch.from_numpy(src),
        "dst": torch.from_numpy(dst),
        "weight": torch.from_numpy(weight),
        "nodes": int(num_items),
        "undirected_edges": int(len(counts)),
        "directed_edges": int(len(src)),
        "total_weight": float(weight.sum()),
    }


def gcn_normalized_adjacency(edge_index: torch.Tensor, edge_weight: torch.Tensor,
                             num_nodes: int, device=None) -> torch.Tensor:
    """PyG ``gcn_norm``: A + I, symmetric D^-1/2 A D^-1/2."""
    device = device or edge_index.device
    src, dst = edge_index
    loop = torch.arange(num_nodes, device=device)
    src_all = torch.cat([src.to(device), loop])
    dst_all = torch.cat([dst.to(device), loop])
    weight = torch.cat([edge_weight.to(device),
                        torch.ones(num_nodes, device=device)])
    degree = torch.zeros(num_nodes, device=device).index_add_(0, dst_all, weight)
    inv_sqrt = degree.clamp_min(1e-12).pow(-0.5)
    norm = inv_sqrt[src_all] * weight * inv_sqrt[dst_all]
    return torch.sparse_coo_tensor(
        torch.stack([src_all, dst_all]), norm, (num_nodes, num_nodes)).coalesce()


def appnp_propagate(x: torch.Tensor, adjacency: torch.Tensor, alpha: float,
                    steps: int) -> torch.Tensor:
    """PyG APPNP: ``H_{t+1} = (1-alpha) A_hat H_t + alpha H0``."""
    h = x
    for _ in range(int(steps)):
        h = torch.sparse.mm(adjacency, h)
        h = (1.0 - float(alpha)) * h + float(alpha) * x
    return h


def graph_loss(quantized: torch.Tensor, item_ids: torch.Tensor,
               graph: dict, tau: float = 0.1, num_anchors: int = 1024) -> torch.Tensor:
    """Paper Eq. L_graph over the induced batch subgraph.

    ``quantized`` is q_i, ``item_ids`` the global item ids of the batch rows.
    Rows with no in-batch neighbour are excluded (B+); columns are the first
    ``num_anchors`` batch items, matching the author's ``graph_loss``.
    """
    device = quantized.device
    batch = quantized.shape[0]
    anchors = min(int(num_anchors), batch)
    pos = torch.full((int(graph["nodes"]),), -1, dtype=torch.long, device=device)
    pos[item_ids.to(device)] = torch.arange(batch, device=device)
    src = graph["src"].to(device)
    dst = graph["dst"].to(device)
    weight = graph["weight"].to(device)
    src_pos = pos[src]
    dst_pos = pos[dst]
    valid = (src_pos >= 0) & (dst_pos >= 0) & (dst_pos < anchors)
    if not bool(valid.any()):
        return quantized.new_zeros(())
    w = quantized.new_zeros((batch, anchors))
    w.index_put_((src_pos[valid], dst_pos[valid]), weight[valid], accumulate=True)
    diagonal = torch.arange(anchors, device=device)
    w[diagonal, diagonal] = 0.0

    row_mass = w.sum(dim=1)
    positive = row_mass > 0
    if not bool(positive.any()):
        return quantized.new_zeros(())
    # Scale fix (Issue #969): raw co-occurrence counts make the weighted sum
    # ~155 and its gradient dominate the RQ objective. The author code carries
    # the commented-out row normalisation; using it turns L_graph into a proper
    # weighted cross-entropy (~log B) while keeping every relative weight.
    w = w / row_mass.clamp_min(1e-12).unsqueeze(1)
    z = F.normalize(quantized, dim=-1)
    sim = z @ z[:anchors].t() / float(tau)
    sim[:anchors].fill_diagonal_(-1e9)
    logp = F.log_softmax(sim, dim=1)
    return -(w * logp).sum(dim=1)[positive].mean()
