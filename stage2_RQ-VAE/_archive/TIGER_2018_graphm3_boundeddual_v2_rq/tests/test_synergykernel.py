import sys,json
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel_m3 as K
def test_gate_formula():
    g=K.kernel_gates([0,0,0,0],.5); assert g['beta_minus']==0 and g['beta_plus']==0
    g=K.kernel_gates([.591745913,.543258965,.510909438,.381336212],.160921687); assert abs(g['beta_minus']-.1904495014)<1e-7 and abs(g['beta_plus']-.0952247507)<1e-7
    g=K.kernel_gates([-.3187145,.6222178,.6609480,.6450862],.40509366); assert abs(g['beta_minus']-.6374290586)<1e-7 and abs(g['beta_plus']-.2677458604)<1e-7
