from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphm4_overlapdamp_v2_rq'; sys.path.insert(0,str(TREE))
import riccikernel_m4 as K
import graphm4 as GM4
graph=K.GC.load_adjacency(K.GC.repo_root().joinpath(*K.GC.GRAPH_REL))
ids=np.asarray(np.load(K.GC.repo_root().joinpath(*K.GC.ITEMS_REL),allow_pickle=False),dtype=np.int64)
arrays,identity=K.build_target(graph,ids,calibration=K.load_calibration())
target,ident=K.save_target(arrays,identity,target_path=ROOT/'results/research/issue663/graphm4_overlapdamp_v2_coords.npz',identity_path=ROOT/'results/research/issue663/graphm4_overlapdamp_v2_identity.json')
base=GM4.build_arrays(graph,ids)
eq={k:bool(np.array_equal(np.asarray(arrays[k]),np.asarray(base[k]))) for k in ('raw','coords','mu','sd','valid','item_ids')}
print(json.dumps({'target':str(target),'sha256':K._sha256(target),'identity':str(ident),'zero_curve_eq':eq,
 'curvatures':identity['curvatures'],'beta_minus':identity['beta_minus'],'beta_plus':identity['beta_plus'],
 'jaccard':{k:identity[k] for k in ('jaccard_q10','jaccard_q50','jaccard_q90','jaccard_mean')},
 'kernel_sph':{k:identity[k] for k in ('kernel_sph_min','kernel_sph_max','kernel_sph_mean')},
 'kernel_weight_mean':identity['kernel_weight_mean']},indent=2))
