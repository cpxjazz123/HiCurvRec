"""The independent reference for the same-anchor ranking loss (never imports the production code).

The distances come from the squared-norm expansion and the hinge mean from the layer-cake identity,
so the two paths agree only if the mathematics agrees.
"""
from __future__ import annotations

import numpy as np


def _distance_expansion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = (a * a).sum(axis=-1) + (b * b).sum(axis=-1) - 2.0 * (a * b).sum(axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


def anchor_ranking_loss_reference(q: np.ndarray, anchor, pos, neg, margin: float) -> float:
    """``mean_i max(0, d_pos - d_neg + margin)`` through the layer-cake identity."""
    anchor = np.asarray(anchor); pos = np.asarray(pos); neg = np.asarray(neg)
    gaps = _distance_expansion(q[pos], q[anchor]) - _distance_expansion(q[neg], q[anchor]) + float(margin)
    clipped = np.maximum(gaps, 0.0)
    if clipped.size == 0:
        return 0.0
    order = np.sort(clipped)
    increments = np.diff(np.concatenate([[0.0], order]))
    levels = order.size - np.arange(order.size)
    return float(np.sum(increments * levels) / clipped.size)
