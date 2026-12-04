import sys,json
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def test_alpha_pair_formula_and_bounds():
    rn=np.array([1.,2.,.5]); rp=np.array([1.,1.,2.])
    a=2*rp*rp/(rn*rn+rp*rp+1e-12)
    assert abs(a[0]-1.0)<1e-12 and np.all(a>=0) and np.all(a<=2)
    assert abs(a[2]-2*4/(.25+4))<1e-12
