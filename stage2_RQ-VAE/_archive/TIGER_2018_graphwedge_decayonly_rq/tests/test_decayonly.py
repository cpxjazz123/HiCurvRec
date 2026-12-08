import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K

def test_decay_only_identity_and_sph_off():
    import json
    d=json.loads((TREE/'target_identity.json').read_text())
    assert d['beta_plus']==0.0 and d['kernel_sph_min']==1.0 and d['kernel_sph_max']==1.0
    assert np.allclose(d['sigma_fine'],3.916952616747518) and np.allclose(d['sigma_coarse'],5.237769609874798)
    assert np.array_equal(K._kernel_pair(np.array([0.0,1.0]),0.0,(1,1),lower_one=True),np.ones(2))
