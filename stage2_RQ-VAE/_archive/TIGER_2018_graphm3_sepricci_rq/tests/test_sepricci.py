import sys
from pathlib import Path
import numpy as np
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import riccikernel_m3 as K

def test_four_limits_and_strict_subspace_separation():
    d_neg = np.array([0.5, 1.0, 2.0])
    d_pos = np.array([0.2, 0.7, 1.4])
    ones = np.ones_like(d_pos)
    assert np.array_equal(K._kernel_pair(d_neg, 0.0, (1, 1), lower_one=False), ones)
    assert np.array_equal(K._kernel_pair(d_pos, 0.0, (1, 1), lower_one=True), ones)
    hyp = K._kernel_pair(d_neg, 0.5, (1, 1), lower_one=False)
    sph = K._kernel_pair(d_pos, 0.5, (1, 1), lower_one=True)
    assert np.allclose(K._kernel_pair(d_neg, 0.5, (1, 1), lower_one=False), hyp, atol=0.0)
    assert np.allclose(K._kernel_pair(d_neg, 0.5, (1, 1), lower_one=False), hyp, atol=0.0)
    assert not np.allclose(K._kernel_pair(d_pos, 0.5, (1, 1), lower_one=True), ones)
    assert abs(K._kernel_pair(np.array([0.0]), 0.5, (1, 1), lower_one=True)[0] - 1.5) < 1e-12
