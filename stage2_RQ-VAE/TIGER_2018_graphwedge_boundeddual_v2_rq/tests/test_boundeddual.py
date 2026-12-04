import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def test_shared_basis():
    d=np.array([.5,1.,2.,4.]); b=.637429; sf,sc=3.917,5.238
    phi=.5*(np.exp(-d*d/(2*sf*sf))+np.exp(-d*d/(2*sc*sc)))
    h=K._kernel_pair(d,b,(sf,sc),lower_one=False); s=K._kernel_pair(d,b,(sf,sc),lower_one=True)
    assert np.max(np.abs(h-((1-b)+b*phi)))<1e-12
    assert np.max(np.abs(s-(1+b*phi)))<1e-12
    assert np.max(np.abs((s-1)/b-(h-(1-b))/b))<1e-12
def test_gates_and_bounds():
    g=K.kernel_gates([0,0,0,0],.5); assert g['beta_minus']==0 and g['beta_plus']==0
    g=K.kernel_gates([.591745913,.543258965,.510909438,.381336212],.160921687); assert abs(g['beta_minus']-.1904495014)<1e-7 and abs(g['beta_plus']-.0952247507)<1e-7
    d=np.array([0.,.5,2.,100.]); h=K._kernel_pair(d,.1904495014,(.658132,.805542),lower_one=False)
    assert h[0]==1.0 and abs(h[-1]-(1-.1904495014))<1e-9 and np.all(h>=1-.1904495014-1e-12) and np.all(h<=1+1e-12)
    g=K.kernel_gates([-.3187145,.6222178,.6609480,.6450862],.40509366); assert abs(g['beta_minus']-.6374290586)<1e-7
