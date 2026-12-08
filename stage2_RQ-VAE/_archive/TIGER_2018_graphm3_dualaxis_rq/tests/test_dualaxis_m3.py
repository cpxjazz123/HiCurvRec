import sys
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import fusion as F
def test_gate_m3():
    rho0,rhoa,l0,la=F.load_stats(Path('results/research/issue572/curvdiff_m3_stats.json'))
    lam,gr,gd=F.rank_gate(rho0,rhoa,l0,la); assert lam==0.0 and F.active_axes(lam)=='euc_only'
def test_target_is_euc():
    a=np.load(TREE.parents[1]/'results/research/issue637/m3_dualaxis_coords.npz',allow_pickle=False)
    b=np.load(TREE.parents[1]/'results/research/issue488/motif_tri_coords.npz',allow_pickle=False)
    for k in ('raw','coords','mu','sd','valid','item_ids'):
        assert np.array_equal(a[k],b[k])
