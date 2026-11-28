"""Issue #289 R04: the bucket-population weights and the weighted hinge mean."""
import numpy as np
import torch

from pair_rank_loss import bucket_sizes, pair_ranking_loss


def test_the_bucket_population_is_the_shared_code_count():
    tokens = np.array([[0, 7], [0, 7], [1, 8], [1, 8], [2, 9]])
    sizes = bucket_sizes(tokens)
    assert sizes.tolist() == [2.0, 2.0, 2.0, 2.0, 1.0]


def test_the_weighted_mean_is_hand_computed():
    q = torch.tensor([[0.0], [1.0], [4.0], [9.0], [0.0], [2.0]], dtype=torch.float64)
    pos_b = torch.tensor([0, 4])
    pos_c = torch.tensor([1, 5])
    neg_d = torch.tensor([2, 0])
    neg_e = torch.tensor([3, 2])
    margin = 10.0
    # group 0: d_pos = 1, d_neg = 5 -> hinge 6; group 1: d_pos = 2, d_neg = 4 -> hinge 8
    unweighted = pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, margin)
    weighted = pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, margin, torch.tensor([1.0, 3.0]))
    assert float(unweighted) == 7.0
    assert float(weighted) == 7.5
    constant = pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, margin, torch.tensor([2.0, 2.0]))
    assert float(constant) == 7.0


def test_invalid_weights_are_rejected():
    q = torch.tensor([[0.0], [1.0], [4.0], [9.0]], dtype=torch.float64)
    pos_b = torch.tensor([0]); pos_c = torch.tensor([1])
    neg_d = torch.tensor([2]); neg_e = torch.tensor([3])
    try:
        pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, 1.0, torch.tensor([0.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("a zero weight must be rejected")
    try:
        pair_ranking_loss(q, pos_b, pos_c, neg_d, neg_e, 1.0, torch.tensor([1.0, 1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("a length mismatch must be rejected")
