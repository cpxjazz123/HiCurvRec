"""Issue #1167: deterministic visible-degree prefix anchoring for v62.

The anchor set is selected from the canonical visible undirected graph only.
No validation/test/future interaction, motif name, or Stage3 result enters the
selection.  A is the smallest prefix of descending (degree, item_id) whose
degree mass reaches the fixed design fraction 0.80.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

COVERAGE = 0.80
MOVE_TOL = 1e-12


def sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array)).tobytes()).hexdigest()


def select_anchor(degree, item_ids=None, *, coverage: float = COVERAGE) -> tuple[np.ndarray, dict]:
    """Return the deterministic anchor mask and its selection report."""
    d = np.asarray(degree, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("degree must be a non-empty vector")
    if not np.all(np.isfinite(d)) or np.any(d < 0.0):
        raise ValueError("degree must be finite and non-negative")
    n = int(d.size)
    ids = np.arange(n, dtype=np.int64) if item_ids is None else np.asarray(item_ids, dtype=np.int64)
    if ids.shape != (n,) or not np.array_equal(np.sort(ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be contiguous 0..N-1")
    total = float(d.sum())
    mask = np.zeros(n, dtype=bool)
    if total <= 0.0:
        return mask, {"coverage": float(coverage), "total_degree": 0.0,
                      "anchor_count": 0, "anchor_degree_mass": 0.0,
                      "anchor_mass_fraction": 0.0, "minimal_prefix": True,
                      "anchor_mask_sha256": sha256(mask)}
    if not (0.0 < float(coverage) <= 1.0):
        raise ValueError("coverage must be in (0, 1]")
    # Primary key: degree descending.  Tie-break: item_id descending, matching
    # the hypothesis's (d_i, i) descending order.
    order = np.lexsort((-ids, -d))
    cum = np.cumsum(d[order])
    target = float(coverage) * total
    k = int(np.searchsorted(cum, target, side="left")) + 1
    k = min(max(k, 1), n)
    mask[order[:k]] = True
    mass = float(d[mask].sum())
    minimal = bool(k == 1 or float(d[order[: k - 1]].sum()) < target - 1e-12)
    return mask, {"coverage": float(coverage), "total_degree": total,
                  "anchor_count": int(mask.sum()), "tail_count": int(n - mask.sum()),
                  "anchor_degree_mass": mass,
                  "anchor_mass_fraction": float(mass / total),
                  "prefix_k": k, "minimal_prefix": minimal,
                  "anchor_mask_sha256": sha256(mask)}


def moved_rows(t0: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(t0, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("target arrays disagree")
    moved = np.any(np.abs(b - a) > MOVE_TOL, axis=1)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != (a.shape[0],):
            raise ValueError("valid mask shape mismatch")
        moved = moved & v
    return moved


def apply_anchor(target: np.ndarray, t0: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    b = np.asarray(target, dtype=np.float64)
    a = np.asarray(t0, dtype=np.float64)
    mask = np.asarray(anchor, dtype=bool)
    if b.shape != a.shape or mask.shape != (b.shape[0],):
        raise ValueError("anchor/target shape mismatch")
    out = b.copy()
    out[mask] = a[mask]
    return out


def tail_report(t0, target, valid, anchor, *, v61_moved: np.ndarray | None = None) -> dict:
    """Hard gate metrics for the non-anchor tail."""
    t0 = np.asarray(t0, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    anchor = np.asarray(anchor, dtype=bool)
    if t0.shape != target.shape or valid.shape != (t0.shape[0],) or anchor.shape != valid.shape:
        raise ValueError("tail inputs disagree")
    moved = moved_rows(t0, target, valid)
    tail = (~anchor) & valid
    overlap = moved & tail
    if v61_moved is not None:
        old = np.asarray(v61_moved, dtype=bool)
        if old.shape != valid.shape:
            raise ValueError("v61 moved mask shape mismatch")
        overlap_v61 = int((overlap & old).sum())
        old_count = int(old.sum())
    else:
        overlap_v61 = 0
        old_count = 0
    denom = float(np.linalg.norm(t0[tail]))
    diff = target[tail] - t0[tail]
    return {
        "anchor_count": int(anchor.sum()),
        "tail_count": int((~anchor).sum()),
        "tail_valid_count": int(tail.sum()),
        "moved_count": int(moved.sum()),
        "tail_moved_count": int(overlap.sum()),
        "tail_moved_fraction": float(overlap.sum() / max(int((~anchor).sum()), 1)),
        "tail_moved_fraction_valid": float(overlap.sum() / max(int(tail.sum()), 1)),
        "tail_relative_target_norm": float(np.linalg.norm(diff) / denom) if denom > 1e-30 else 0.0,
        "v61_moved_count": old_count,
        "tail_v61_moved_intersection": overlap_v61,
        "tail_v61_moved_nonempty": bool(overlap_v61 > 0),
        "tail_moved_nonempty": bool(overlap.sum() > 0),
        "anchor_mask_sha256": sha256(anchor),
        "moved_mask_sha256": sha256(moved),
    }


@dataclass(frozen=True)
class Anchor:
    mask: np.ndarray
    degree: np.ndarray
    report: dict

    @classmethod
    def from_adjacency(cls, adjacency, item_ids=None):
        a = adjacency.tocsr() if hasattr(adjacency, "tocsr") else None
        if a is None:
            raise TypeError("adjacency must be a scipy sparse matrix")
        if a.shape[0] != a.shape[1]:
            raise ValueError("adjacency must be square")
        degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
        mask, report = select_anchor(degree, item_ids)
        return cls(mask=mask, degree=degree, report=report)
