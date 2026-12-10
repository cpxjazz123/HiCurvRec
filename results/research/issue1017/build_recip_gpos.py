"""Issue #1017: build and save the deterministic recip g>0 same-target evidence."""
import sys
from pathlib import Path
import numpy as np
T=Path('stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq').resolve(); sys.path.insert(0,str(T))
import geokernel_v23_recip as K, graphrecip as GR
cal=K.load_calibration(); graph=GR.load_forward(Path('assets/behavior_graph_2018/forward.npz'))
ids=np.asarray(cal['item_ids'],dtype=np.int64)
arrays,identity=K.build_target(graph,ids,calibration=cal,gain=0.01)
out=Path('results/research/issue1017/recip_gpos_coords.npz')
ident=Path('results/research/issue1017/RECIP_GPOS_IDENTITY.json')
K.save_target(arrays,identity,target_path=out,identity_path=ident)
print('saved',out,ident)
