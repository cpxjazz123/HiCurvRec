import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel_m3 as K
def test_shared_basis():
    d=np.array([.2,.5,1.,2.]); b=.1904495014; sf,sc=.658132,.805542
    phi=.5*(np.exp(-d*d/(2*sf*sf))+np.exp(-d*d/(2*sc*sc)))
    h=K._kernel_pair(d,b,(sf,sc),lower_one=False); s=K._kernel_pair(d,b,(sf,sc),lower_one=True)
    assert np.max(np.abs(h-((1-b)+b*phi)))<1e-12
    assert np.max(np.abs(s-(1+b*phi)))<1e-12
def test_gates_and_bounds():
    g=K.kernel_gates([0,0,0,0],.5); assert g['beta_minus']==0 and g['beta_plus']==0
    g=K.kernel_gates([.591745913,.543258965,.510909438,.381336212],.160921687); assert abs(g['beta_minus']-.1904495014)<1e-7 and abs(g['beta_plus']-.0952247507)<1e-7
    d=np.array([0.,.2,1.,100.]); h=K._kernel_pair(d,.1904495014,(.658132,.805542),lower_one=False)
    assert h[0]==1.0 and abs(h[-1]-(1-.1904495014))<1e-9 and np.all(h>=1-.1904495014-1e-12)
