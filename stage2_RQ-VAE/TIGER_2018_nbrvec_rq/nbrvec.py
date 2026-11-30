"""Issue #350: the behaviour-neighbour multi-hot input and its weighted reconstruction loss."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EDGE_WEIGHT = 0.5   # fixed split between the edge and the non-edge part
NONEDGE_WEIGHT = 0.5


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "stage1_GeneEmbedding").is_dir() and (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("repository root not found above " + __file__)


def load_matrix(root: Path | None = None) -> np.ndarray:
    """[n, n] float32 multi-hot of the undirected training graph (no self loops)."""
    root = Path(root) if root else repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.graph_infra.behavior_graph_2018 import load as load_graph
    und = load_graph().undirected.tocsr()
    n = und.shape[0]
    dense = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        dense[i, und.indices[und.indptr[i]:und.indptr[i + 1]]] = 1.0
    np.fill_diagonal(dense, 0.0)
    return dense


def weighted_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-item balanced BCE: mean over edges and mean over non-edges, fixed weights."""
    if logits.shape != target.shape:
        raise ValueError("logits and target must share the shape")
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    deg = target.sum(dim=1)
    n = target.shape[1]
    edge_mask = target
    nonedge_mask = 1.0 - target
    edge_mean = (bce * edge_mask).sum(dim=1) / deg.clamp(min=1.0)
    nonedge_mean = (bce * nonedge_mask).sum(dim=1) / (n - deg).clamp(min=1.0)
    return (EDGE_WEIGHT * edge_mean + NONEDGE_WEIGHT * nonedge_mean).mean()
