"""Issue #287: the curvature-selected relative pair ranking on the **L1 selected codeword**.

The mechanism reuses the frozen Issue #274 pair index (the curvature-selected positive/negative
outer pairs, selected offline and read-only) and the frozen margin, but the distance that the
ranking supervises is now the distance between the **L1 codeword that the model actually selected**
for each item, not the sum of the three levels.

    q_L1 = c_L1(x)   with c_L1(x) the selected L1 codeword embedding

    L_geo = mean over the groups of  max(0, ||q_L1(B) - q_L1(C)|| - ||q_L1(D) - q_L1(E)|| + m)

Why this is the single main change of this round (#287 section 3): Issue #274 ranked the final hard
representation ``q = sum_l c_l``, so the ranking signal could be absorbed by the L2/L3 codebooks and
the exported L1 prefix stayed unchanged (P below TIGER, N down, collision ~15 %). Ranking the L1
codeword forces the L1 codebook to carry the behavioural ordering.

Properties that are preserved from #274 and are asserted by the tests:
  * the curvature value never enters this module: it is used only by the offline index builder;
  * the selected codeword is the **hard** selection (an argmin through the codebook path), never a
    soft assignment;
  * the margin is a frozen positive constant, identical for every valid sample;
  * the gradient reaches the L1 codebook through the embedding lookup; the level selection is an
    argmin, so the encoder receives no gradient from this term.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

#: the frozen margin, calibrated in advance on the frozen TIGER's training-pair distance scale
#: (results/research/issue274/baselines.json).  Identical for every valid sample.
MARGIN = 0.2529585361480713

#: the VQ level whose selected codeword the ranking supervises (0 = L1).
LEVEL = 0


class PairIndex:
    """The frozen positive/negative pair index (read-only for the model)."""

    def __init__(self, centre, pos_b, pos_c, neg_d, neg_e, pos_curvature, neg_curvature,
                 is_holdout, train_mask=None):
        self.centre = np.asarray(centre, dtype=np.int64)
        self.pos_b = np.asarray(pos_b, dtype=np.int64)
        self.pos_c = np.asarray(pos_c, dtype=np.int64)
        self.neg_d = np.asarray(neg_d, dtype=np.int64)
        self.neg_e = np.asarray(neg_e, dtype=np.int64)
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
    def load(cls, path) -> "PairIndex":
        data = np.load(Path(path))
        return cls(data["centre"], data["pos_b"], data["pos_c"], data["neg_d"], data["neg_e"],
                   data["pos_curvature"], data["neg_curvature"], data["is_holdout"])

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        """A deterministic sample of training group positions."""
        if count <= 0:
            return np.zeros(0, dtype=np.int64)
        if count >= self.train_groups.size:
            return self.train_groups
        picked = rng.choice(self.train_groups.size, size=count, replace=False)
        return self.train_groups[np.sort(picked)]

    def items_of(self, groups: np.ndarray) -> np.ndarray:
        """The unique items referenced by the sampled groups."""
        if groups.size == 0:
            return np.zeros(0, dtype=np.int64)
        stacked = np.concatenate([self.pos_b[groups], self.pos_c[groups],
                                  self.neg_d[groups], self.neg_e[groups]])
        return np.unique(stacked)

    def rows_of(self, groups: np.ndarray, items: np.ndarray):
        """The row of every group's four items inside the gathered item array."""
        lookup = {int(item): row for row, item in enumerate(items)}
        pos_b = np.array([lookup[int(v)] for v in self.pos_b[groups]], dtype=np.int64)
        pos_c = np.array([lookup[int(v)] for v in self.pos_c[groups]], dtype=np.int64)
        neg_d = np.array([lookup[int(v)] for v in self.neg_d[groups]], dtype=np.int64)
        neg_e = np.array([lookup[int(v)] for v in self.neg_e[groups]], dtype=np.int64)
        return pos_b, pos_c, neg_d, neg_e


def hard_level_embedding(tokens: torch.Tensor, vq_layers, level: int = LEVEL) -> torch.Tensor:
    """The hard selected codeword embedding of one VQ level.

    ``tokens`` is ``[items, levels]`` of the selected code indices; the result is ``[items, dim]``
    and is differentiable with respect to that level's codebook embeddings only.
    """
    if tokens.ndim != 2:
        raise ValueError("tokens must be [items, levels]")
    if tokens.shape[1] != len(vq_layers):
        raise ValueError("one token column per VQ level is required")
    if not 0 <= int(level) < len(vq_layers):
        raise IndexError("the requested VQ level does not exist")
    codebook = vq_layers[int(level)].get_code_embs()
    return F.embedding(tokens[:, int(level)], codebook)


def scaled_ste_q(c1: torch.Tensor, z: torch.Tensor, beta_c: float, beta_e: float) -> torch.Tensor:
    """Issue #289 R01: the per-module scaled straight-through behavioural path.

    The forward value is bit-identical to the **real hard selected L1 codeword** ``c1``; the backward
    routes ``beta_c`` to the codeword embedding and ``beta_e`` to the encoder output ``z``, so the
    same distance-ranking loss updates both modules with their *own* budget (the #287 R3's single
    lambda bound the tiny L1 reconstruction gradient and starved the encoder to 0.0185 % of its own).
    """
    if not (beta_c > 0.0 and beta_e > 0.0):
        raise ValueError("both behavioural scales must be positive")
    if c1.shape != z.shape:
        raise ValueError("c1 and z must share the shape")
    return c1.detach() + float(beta_c) * (c1 - c1.detach()) + float(beta_e) * (z - z.detach())


def pair_distances(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e):
    """The two pair distances of every group."""
    pos_b = torch.as_tensor(pos_b, device=q.device, dtype=torch.long)
    pos_c = torch.as_tensor(pos_c, device=q.device, dtype=torch.long)
    neg_d = torch.as_tensor(neg_d, device=q.device, dtype=torch.long)
    neg_e = torch.as_tensor(neg_e, device=q.device, dtype=torch.long)
    if q.ndim != 2:
        raise ValueError("q must be [items, dim]")
    lengths = {int(torch.as_tensor(v).numel()) for v in (pos_b, pos_c, neg_d, neg_e)}
    if len(lengths) != 1:
        raise ValueError("the four pair index arrays must have the same length")
    if int(torch.max(pos_b)) >= q.shape[0] or int(torch.max(pos_c)) >= q.shape[0] \
            or int(torch.max(neg_d)) >= q.shape[0] or int(torch.max(neg_e)) >= q.shape[0]:
        raise IndexError("a pair index points outside the representation")
    d_pos = torch.linalg.vector_norm(q[pos_b] - q[pos_c], dim=-1)
    d_neg = torch.linalg.vector_norm(q[neg_d] - q[neg_e], dim=-1)
    return d_pos, d_neg


def pair_ranking_loss(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e, margin: float = MARGIN,
                      weight=None) -> torch.Tensor:
    """``mean over the groups of max(0, d_pos - d_neg + margin)``.

    Issue #289 R04: with ``weight`` the mean is group-weighted (``sum(w*hinge)/sum(w)``), so the
    hinge on the groups whose negative pair lives in a large L1 bucket can carry more of the loss.
    """
    if not (margin > 0):
        raise ValueError("the margin must be positive")
    d_pos, d_neg = pair_distances(q, pos_b, pos_c, neg_d, neg_e)
    if d_pos.numel() == 0:
        return q.sum() * 0.0
    hinge = torch.relu(d_pos - d_neg + float(margin))
    if weight is None:
        return hinge.mean()
    w = torch.as_tensor(weight, device=q.device, dtype=q.dtype)
    if w.numel() != hinge.numel():
        raise ValueError("one weight per group is required")
    if not bool(torch.all(w > 0)):
        raise ValueError("the group weights must be positive")
    return (hinge * w).sum() / w.sum()


def bucket_sizes(tokens, level: int = LEVEL) -> "np.ndarray":
    """Issue #289 R04: the L1 bucket population of every item.

    ``tokens`` is ``[items, levels]`` of the selected code indices; the result is, per item, the
    number of items that share its L1 code — the population the validation N counts.
    """
    codes = np.asarray(tokens)[:, int(level)].astype(np.int64)
    if codes.ndim != 1 or codes.size == 0:
        raise ValueError("one code column is required")
    if codes.min() < 0:
        raise ValueError("code indices must be non-negative")
    counts = np.bincount(codes)
    return counts[codes].astype(np.float64)


def pair_ranking_diagnostics(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e,
                              margin: float = MARGIN) -> dict:
    """The loss plus the diagnostics the issue asks the training log to carry."""
    d_pos, d_neg = pair_distances(q, pos_b, pos_c, neg_d, neg_e)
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
