import json
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]
def test_motif_curvatures():
    s=json.loads((TREE.parents[1]/'results/research/issue572/curvdiff_stats.json').read_text())
    c=np.asarray(s['curvatures']); cm=float(np.max(np.maximum(-c,0))); cp=float(np.max(np.maximum(c,0)))
    assert abs(cm-0.31871452927589417)<1e-12 and abs(cp-0.6609480381011963)<1e-12
def test_lambda_and_initial():
    import sys; sys.path.insert(0,str(TREE))
    import fusion as F
    rho0,rhoa,l0,la=F.load_stats(TREE.parents[1]/'results/research/issue572/curvdiff_stats.json')
    lam,_,_=F.rank_gate(rho0,rhoa,l0,la); assert lam==1.0
    assert min(0.25,lam*0.31871452927589417)==0.25 and min(0.25,lam*0.6609480381011963)==0.25
