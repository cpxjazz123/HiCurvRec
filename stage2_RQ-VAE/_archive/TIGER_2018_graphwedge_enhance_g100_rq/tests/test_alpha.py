import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K

def test_alpha_endpoints_and_limits():
    assert K.ALPHA_POS_IN_DECAY == 1.0 and K.GAMMA_NEG_IN_ENHANCE == 1.0
    dn=np.array([.5,1.0]); dp=np.array([.2,.7])
    d0=np.sqrt(dn*dn); d5=np.sqrt(dn*dn+.5*dp*dp); d1=np.sqrt(dn*dn+dp*dp)
    assert np.all(d0 <= d5) and np.all(d5 <= d1)
    beta=.5
    assert np.array_equal(K._kernel_pair(dn,0.0,(1,1),lower_one=False), np.ones_like(dn))
    assert np.array_equal(K._kernel_pair(dp,0.0,(1,1),lower_one=True), np.ones_like(dp))
    assert abs(K._kernel_pair(np.array([0.0]),beta,(1,1),lower_one=True)[0]-(1+beta)) < 1e-12
