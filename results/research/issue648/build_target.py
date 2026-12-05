from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphm3_overlapdamp_v2_rq'
sys.path.insert(0,str(TREE))
import riccikernel_m3 as K
import graphm3 as GM3
graph=K.GC.load_adjacency(K.GC.repo_root().joinpath(*K.GC.GRAPH_REL))
ids=np.asarray(np.load(K.GC.repo_root().joinpath(*K.GC.ITEMS_REL),allow_pickle=False),dtype=np.int64)
# full v2 target
arrays,identity=K.build_target(graph,ids,calibration=K.load_calibration())
target,ident=K.save_target(arrays,identity,target_path=ROOT/'results/research/issue648/graphm3_overlapdamp_v2_coords.npz',identity_path=ROOT/'results/research/issue648/graphm3_overlapdamp_v2_identity.json')
# beta=0 end-to-end equivalence with the frozen m3 target
a=GM3.triangle_adjacency(graph)
zero=K.kernel_adjacency(a,K.load_calibration()['curvatures'],K.load_calibration()['raw'],K.load_calibration()['block_scales'],beta_minus=0.0,beta_plus=0.0,gain=0.0)
z_arrays,z_diag=K._build_arrays_baseline(zero,ids)
base_arrays=GM3.build_arrays(graph,ids)
eq={k:bool(np.array_equal(np.asarray(z_arrays[k]),np.asarray(base_arrays[k]))) for k in ('raw','coords','mu','sd','valid','item_ids')}
eq['content_digest']=str(z_arrays['content_digest'])==str(base_arrays['content_digest'])
print(json.dumps({'target':str(target),'sha256':K._sha256(target),'identity':str(ident),
 'zero_curvature_equivalent':eq,'zero_diag':identity['zero_diag'],
 'curvatures':identity['curvatures'],'beta_minus':identity['beta_minus'],'beta_plus':identity['beta_plus'],
 'jaccard':{k:identity[k] for k in ('jaccard_q10','jaccard_q50','jaccard_q90','jaccard_mean')},
 'kernel_sph':{k:identity[k] for k in ('kernel_sph_min','kernel_sph_max','kernel_sph_mean')},
 'kernel_weight_mean':identity['kernel_weight_mean']},indent=2))
