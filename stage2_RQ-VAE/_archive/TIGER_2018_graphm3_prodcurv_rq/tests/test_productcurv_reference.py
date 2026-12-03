"""Differential test: batched production vs independent numpy reference (#509)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import productcurv as PC  # noqa: E402
import productcurv_reference as REF  # noqa: E402


def test_reference_agrees_with_the_batched_product_loss():
    rng = np.random.default_rng(509)
    prediction = rng.normal(size=(17, 32))
    target = rng.normal(size=(17, 32)) * 3.0
    valid = np.ones(17, dtype=bool)
    valid[[2, 9]] = False
    alpha_h, alpha_s = 0.35, -0.25
    gate = np.asarray([0.5, 0.3, 0.2])
    prod = PC.ProductCurv().double()
    with torch.no_grad():
        prod.alpha_h.fill_(alpha_h)
        prod.alpha_s.fill_(alpha_s)
        prod.gamma.copy_(torch.log(torch.as_tensor(gate)))
    pred = torch.as_tensor(prediction, dtype=torch.float64)
    tgt = torch.as_tensor(target, dtype=torch.float64)
    mask = torch.as_tensor(valid)
    reference_point, reference_rel = REF.product_reference_terms(
        prediction, target, valid, gate, alpha_h, alpha_s)
    point = float(PC.coordinate_huber(pred, tgt, mask).double())
    relation = float(PC.relational_loss(pred, tgt, mask, prod).double())
    assert abs(point - reference_point) < 1e-9, (point, reference_point)
    assert abs(relation - reference_rel) < 1e-9, (relation, reference_rel)


def test_reference_pairs_match_the_production_pairing():
    for rows in (2, 5, 33, 37):
        left, right = REF.pairs(rows)
        pleft, pright = PC.pair_indices(rows)
        assert np.array_equal(left, pleft.numpy())
        assert np.array_equal(right, pright.numpy())


def test_reference_factor_geometry_matches_at_an_arbitrary_curvature():
    rng = np.random.default_rng(511)
    vector = rng.normal(size=32)
    for alpha_h, alpha_s in ((0.0, 0.0), (1.2, -0.9), (-2.0, 2.0)):
        c_minus = PC.CMAX_DEFAULT / (1.0 + np.exp(-alpha_h))
        c_plus = PC.CMAX_DEFAULT / (1.0 + np.exp(-alpha_s))
        rows = rng.normal(size=(4, 32))
        left, right = PC.pair_indices(4)
        prod = PC.ProductCurv().double()
        with torch.no_grad():
            prod.alpha_h.fill_(alpha_h)
            prod.alpha_s.fill_(alpha_s)
        d_h, d_e, d_s = prod.factor_distances(torch.as_tensor(rows), left, right)
        ref_h = [REF.dist_c(REF.exp0(REF.radial_compress(rows[i, :PC.DIM_H]), -c_minus),
                            REF.exp0(REF.radial_compress(rows[j, :PC.DIM_H]), -c_minus),
                            -c_minus) for i, j in zip(left.tolist(), right.tolist())]
        ref_s = [REF.dist_c(REF.exp0(REF.radial_compress(rows[i, PC.DIM_H + PC.DIM_E:]), c_plus),
                            REF.exp0(REF.radial_compress(rows[j, PC.DIM_H + PC.DIM_E:]), c_plus),
                            c_plus) for i, j in zip(left.tolist(), right.tolist())]
        assert np.allclose(d_h.detach().numpy(), ref_h, atol=1e-12)
        assert np.allclose(d_s.detach().numpy(), ref_s, atol=1e-12)
        assert np.allclose(d_e.detach().numpy(),
                           [np.linalg.norm(rows[i, PC.DIM_H:PC.DIM_H + PC.DIM_E]
                                           - rows[j, PC.DIM_H:PC.DIM_H + PC.DIM_E])
                            for i, j in zip(left.tolist(), right.tolist())], atol=1e-12)
