"""Issue #287 round 2: the same-anchor behavioural pair ranking on the selected L1 codeword.

The frozen sample set is the **same-anchor** index of Issue #287 round 2: for every anchor item a
the positive candidate is a **direct neighbour** (an observed training-graph relation) and the
negative candidate is a **distance-two co-neighbour** (no edge; an unobserved pair, recorded as a
potential false negative).  The curvature only screened the candidates inside a comparability group
offline; it is not an input of this module.

The supervised distance is the distance between the **actually selected L1 codewords**:

    q_L1 = c_L1(x)  with c_L1(x) the selected L1 codeword embedding

    L_geo = mean over the groups of  max(0, ||q_L1(a) - q_L1(pos)|| - ||q_L1(a) - q_L1(neg)|| + m)

The margin ``m`` is frozen in advance on the frozen TIGER L1 codebook (MARGIN_287.json): the median
of (d_negative - d_positive) over the same frozen pairs.

Properties asserted by the tests:
  * the curvature never enters this module;
  * the distance uses the hard selected codeword, never a soft assignment;
  * the gradient reaches the L1 codebook only; the encoder and L2/L3 receive nothing;
  * the margin is a frozen positive constant, identical for every sample.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

#: the frozen margin, calibrated once on the frozen TIGER L1 codebook (MARGIN_287.json)
MARGIN = 0.00643804669380188

#: the VQ level whose selected codeword the ranking supervises (0 = L1).
LEVEL = 0


class SameAnchorIndex:
    """The frozen same-anchor pair index (read-only for the model)."""

    def __init__(self, anchor, pos, neg, pos_curvature, neg_curvature, is_holdout, train_mask=None):
        self.anchor = np.asarray(anchor, dtype=np.int64)
        self.pos = np.asarray(pos, dtype=np.int64)
        self.neg = np.asarray(neg, dtype=np.int64)
        self.pos_curvature = np.asarray(pos_curvature, dtype=np.float64)
        self.neg_curvature = np.asarray(neg_curvature, dtype=np.float64)
        self.is_holdout = np.asarray(is_holdout, dtype=bool)
        if train_mask is None:
            train_mask = ~self.is_holdout
        self.train_mask = np.asarray(train_mask, dtype=bool)
        self.train_groups = np.flatnonzero(self.train_mask)
        if self.train_groups.size == 0:
            raise ValueError("the pair index has no training group")

    @classmethod
    def load(cls, path) -> "SameAnchorIndex":
        data = np.load(Path(path))
        return cls(data["anchor"], data["pos"], data["neg"], data["pos_curvature"],
                   data["neg_curvature"], data["is_holdout"])

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        if count <= 0:
            return np.zeros(0, dtype=np.int64)
        if count >= self.train_groups.size:
            return self.train_groups
        picked = rng.choice(self.train_groups.size, size=count, replace=False)
        return self.train_groups[np.sort(picked)]

    def items_of(self, groups: np.ndarray) -> np.ndarray:
        if groups.size == 0:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate([self.anchor[groups], self.pos[groups], self.neg[groups]]))

    def rows_of(self, groups: np.ndarray, items: np.ndarray):
        lookup = {int(item): row for row, item in enumerate(items)}
        anchor = np.array([lookup[int(v)] for v in self.anchor[groups]], dtype=np.int64)
        pos = np.array([lookup[int(v)] for v in self.pos[groups]], dtype=np.int64)
        neg = np.array([lookup[int(v)] for v in self.neg[groups]], dtype=np.int64)
        return anchor, pos, neg


def hard_level_embedding(tokens: torch.Tensor, vq_layers, level: int = LEVEL) -> torch.Tensor:
    """The hard selected codeword embedding of one VQ level."""
    if tokens.ndim != 2:
        raise ValueError("tokens must be [items, levels]")
    if tokens.shape[1] != len(vq_layers):
        raise ValueError("one token column per VQ level is required")
    if not 0 <= int(level) < len(vq_layers):
        raise IndexError("the requested VQ level does not exist")
    codebook = vq_layers[int(level)].get_code_embs()
    return F.embedding(tokens[:, int(level)], codebook)


def differentiable_sinkhorn(distances: torch.Tensor, epsilon: float = 0.003,
                            iterations: int = 5) -> torch.Tensor:
    """The level's Sinkhorn assignment, differentiable.

    The production ``sinkhorn`` is decorated with ``@torch.no_grad()`` (the assignment is a constant
    for the training forward), so the straight-through path needs a differentiable twin.  The
    algorithm is the same, line by line; the test asserts that the two agree on the same input.
    """
    q = torch.exp(-distances / epsilon)
    batch_size, codebook_size = q.shape
    q = q / q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    for _ in range(iterations):
        q = q / q.sum(0, keepdim=True)
        q = q / codebook_size
        q = q / q.sum(1, keepdim=True)
        q = q / batch_size
    q = q * batch_size
    return q


def ste_level_embedding(encoded: torch.Tensor, layer, tokens: torch.Tensor,
                         level: int = LEVEL) -> torch.Tensor:
    """The hard selected codeword with the straight-through gradient path to the encoder.

    The **forward value is the hard selected codeword** (the real SID semantics), while the backward
    passes through the level's soft (Sinkhorn) assignment, so the encoder - the module that decides
    *which* items share a code - receives the ranking gradient as well.
    """
    cost = layer._distances(encoded)
    centered = layer.center_distance(cost).double()
    soft = differentiable_sinkhorn(centered, layer.sk_epsilon, layer.sk_iters).to(cost.dtype)
    soft_codeword = soft @ layer.get_code_embs()
    hard = F.embedding(tokens[:, int(level)], layer.get_code_embs())
    return hard + (soft_codeword - soft_codeword.detach())


def anchor_distances(q: torch.Tensor, anchor, pos, neg):
    """The positive and negative distances of every group (both share the anchor)."""
    anchor = torch.as_tensor(anchor, device=q.device, dtype=torch.long)
    pos = torch.as_tensor(pos, device=q.device, dtype=torch.long)
    neg = torch.as_tensor(neg, device=q.device, dtype=torch.long)
    if q.ndim != 2:
        raise ValueError("q must be [items, dim]")
    lengths = {int(torch.as_tensor(v).numel()) for v in (anchor, pos, neg)}
    if len(lengths) != 1:
        raise ValueError("the three index arrays must have the same length")
    for v in (anchor, pos, neg):
        if int(torch.max(v)) >= q.shape[0]:
            raise IndexError("a pair index points outside the representation")
    d_pos = torch.linalg.vector_norm(q[pos] - q[anchor], dim=-1)
    d_neg = torch.linalg.vector_norm(q[neg] - q[anchor], dim=-1)
    return d_pos, d_neg


def anchor_ranking_loss(q: torch.Tensor, anchor, pos, neg, margin: float = MARGIN) -> torch.Tensor:
    """``mean over the groups of max(0, d_pos - d_neg + margin)``."""
    if not (margin > 0):
        raise ValueError("the margin must be positive")
    d_pos, d_neg = anchor_distances(q, anchor, pos, neg)
    if d_pos.numel() == 0:
        return q.sum() * 0.0
    return torch.relu(d_pos - d_neg + float(margin)).mean()


def anchor_ranking_diagnostics(q: torch.Tensor, anchor, pos, neg, margin: float = MARGIN) -> dict:
    d_pos, d_neg = anchor_distances(q, anchor, pos, neg)
    hinge = torch.relu(d_pos - d_neg + float(margin))
    with torch.no_grad():
        return {
            "pair_loss": float(hinge.mean()) if hinge.numel() else 0.0,
            "ranking_accuracy": float((d_pos < d_neg).float().mean()) if hinge.numel() else float("nan"),
            "margin_satisfaction_rate": float((d_pos + float(margin) <= d_neg).float().mean())
            if hinge.numel() else float("nan"),
            "mean_distance_gap": float((d_neg - d_pos).mean()) if hinge.numel() else float("nan"),
            "mean_positive_distance": float(d_pos.mean()) if hinge.numel() else float("nan"),
            "mean_negative_distance": float(d_neg.mean()) if hinge.numel() else float("nan"),
            "hinge_active_fraction": float((hinge > 0).float().mean()) if hinge.numel() else float("nan"),
        }
