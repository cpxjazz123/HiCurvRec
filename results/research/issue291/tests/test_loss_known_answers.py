"""Issue #291: hand-computed known answers for the weighted positive loss.

The frozen distance path (the r48k2 curvature Poincare distance) is covered by the identity
test; these cases isolate the weighting algebra by pinning the distance matrix, so every CE
row value is a closed form written into the test by hand.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_kwt_rq" / "train_rqvae.py"

FIXED_DISTANCES = torch.tensor([[1.0, 1.05], [1.02, 1.0]])  # [source row, candidate column]


def _load():
    tree = str(WT.parent)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    spec = importlib.util.spec_from_file_location("k291_wt_train_known", WT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["k291_wt_train_known"] = module
    spec.loader.exec_module(module)
    from model import r48k_geometry as geometry
    geometry.behaviour_distances = lambda source, candidates, k_s, k_t: FIXED_DISTANCES.to(source.device)
    return module


def _batch():
    """Two non-self positives (0->1, 2->0); the distances are pinned, residuals are inert."""
    residuals = torch.zeros(1, 4, 2, dtype=torch.float32)   # [1 level, 2B, dim]
    sources = torch.tensor([0, 2], dtype=torch.int64)
    targets = torch.tensor([1, 0], dtype=torch.int64)
    return residuals, sources, targets


def _hand_ces(temperature: float):
    # row 0: diag 1.0, other 1.05 -> CE = log(1 + exp(-0.05/T))
    # row 1: diag 1.0, other 1.02 -> CE = log(1 + exp(-0.02/T))
    return (math.log(1.0 + math.exp(-0.05 / temperature)),
            math.log(1.0 + math.exp(-0.02 / temperature)))


def test_hand_computed_unit_case():
    module = _load()
    residuals, sources, targets = _batch()
    temperature = module.BEHAVIOR_TEMPERATURE
    ce0, ce1 = _hand_ces(temperature)
    expected = (ce0 + ce1) / 2.0
    got = module.behavior_contrastive_loss(residuals, sources, targets,
                                           pair_weights=torch.ones(2))
    assert abs(float(got) - expected) < 1e-6, (float(got), expected)


def test_hand_computed_weighted_case():
    module = _load()
    residuals, sources, targets = _batch()
    temperature = module.BEHAVIOR_TEMPERATURE
    ce0, ce1 = _hand_ces(temperature)
    weights = torch.tensor([1.25, 0.75])          # mean 1 -> no renormalisation happens
    expected = (1.25 * ce0 + 0.75 * ce1) / 2.0
    got = module.behavior_contrastive_loss(residuals, sources, targets, pair_weights=weights)
    assert abs(float(got) - expected) < 1e-6, (float(got), expected)


def test_hand_computed_fallback_and_renormalisation():
    module = _load()
    residuals, sources, targets = _batch()
    temperature = module.BEHAVIOR_TEMPERATURE
    ce0, ce1 = _hand_ces(temperature)
    # row0 fallback (NaN -> weight 1), row1 defined weight 1.5 -> own scale 1/1.5
    weights = torch.tensor([float("nan"), 1.5])
    expected = (1.0 * ce0 + (1.5 / 1.5) * ce1) / 2.0
    got = module.behavior_contrastive_loss(residuals, sources, targets, pair_weights=weights)
    assert abs(float(got) - expected) < 1e-6, (float(got), expected)


def test_weights_of_equal_rows_leave_the_mean_unchanged():
    module = _load()
    residuals, sources, targets = _batch()
    temperature = module.BEHAVIOR_TEMPERATURE
    module.geometry = None  # no-op anchor so the patched distance stays visible
    # equal rows: distance matrix with identical off-diagonals for both rows
    from model import r48k_geometry as geometry
    geometry.behaviour_distances = lambda source, candidates, k_s, k_t: torch.tensor(
        [[1.0, 1.05], [1.05, 1.0]])
    unit = module.behavior_contrastive_loss(residuals, sources, targets,
                                            pair_weights=torch.ones(2))
    weighted = module.behavior_contrastive_loss(residuals, sources, targets,
                                                pair_weights=torch.tensor([1.25, 0.75]))
    assert abs(float(unit) - float(weighted)) < 1e-6


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
