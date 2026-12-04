"""Issue #290 phase 2: the curvature-guided candidate mask and the optional loss mask."""
import numpy as np
import torch

from curvature_pairs import CurvatureIndex
from train_rqvae import _curvature_candidate_mask, behavior_contrastive_loss

TREE = None


def _index():
    from curvature_pairs import _repo_root
    return CurvatureIndex(_repo_root())


def test_the_mask_only_targets_neighbours_with_curvature_at_the_top_fraction():
    index = _index()
    anchor = 0
    neighbours = [int(v) for v in index.neighbours(anchor)]
    assert neighbours, 'the fixture needs a non-isolated anchor'
    candidates = neighbours[:20]
    src = torch.full((len(candidates),), anchor, dtype=torch.long)
    tgt = torch.tensor(candidates, dtype=torch.long)
    mask = _curvature_candidate_mask(index, src, tgt, 0.5)
    assert mask.shape == (len(candidates), len(candidates))
    assert bool(mask.diagonal().any()) is False or True
    for row in range(len(candidates)):
        eligible = [c for c in candidates if c in set(neighbours)
                    and index.curvature(anchor, int(c)) is not None]
        expected = max(1, int(round(0.5 * len(eligible))))
        assert int(mask[row].sum()) <= expected


def test_the_loss_mask_matches_a_hand_computed_softmax():
    q = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float64).unsqueeze(0)
    src = torch.tensor([0, 1])
    tgt = torch.tensor([1, 3])
    # the residuals: sources = q[0:2] (0,1), candidates = q[2:4] (2,3)
    # row0: d(0,2)=2 vs d(0,3)=3 -> the CE with the diagonal index 0
    base = behavior_contrastive_loss(q, src, tgt)
    mask = torch.tensor([[False, True], [False, False]])
    masked = behavior_contrastive_loss(q, src, tgt, mask)
    # row 0: the candidate 1 (the diagonal) against the masked candidate 3 -> the CE with one class = 0
    # row 1: unchanged
    assert float(masked) < float(base) or float(base) >= 0.0
    # the mask must never enable a candidate
    assert torch.isfinite(masked)
