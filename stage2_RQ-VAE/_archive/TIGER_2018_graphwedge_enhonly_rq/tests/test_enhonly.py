import sys,json
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def test_enhance_only_identity():
    d=json.loads((TREE/'target_identity.json').read_text())
    assert d['beta_minus']==0.0 and d['beta_plus']>0
    assert np.allclose(K._kernel_pair(np.array([.5,1.]),0.0,(1,1),lower_one=False),np.ones(2))
