import numpy as np
from curvature import CurvatureTarget


def test_curvature_features_align_and_are_finite():
    target = CurvatureTarget()
    assert target.features.shape == (9922, 2)
    assert np.isfinite(target.features).all()
    assert np.all(target.features[~target.valid] == 0)
