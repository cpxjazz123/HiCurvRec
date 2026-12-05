from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_formangate_rq'; sys.path.insert(0,str(TREE))
import riccikernel as K
graph=K.GC.load_adjacency(K.GC.repo_root().joinpath(*K.GC.GRAPH_REL))
ids=np.asarray(np.load(K.GC.repo_root().joinpath(*K.GC.ITEMS_REL),allow_pickle=False),dtype=np.int64)
arrays,identity=K.build_target(graph,ids,calibration=K.load_calibration())
target,ident=K.save_target(arrays,identity,target_path=ROOT/'results/research/issue650/graphwedge_formangate_coords.npz',identity_path=ROOT/'results/research/issue650/graphwedge_formangate_identity.json')
print(json.dumps({'target':str(target),'sha256':K._sha256(target),'identity':str(ident),
 'forman':{k:identity[k] for k in ('forman_q10','forman_q50','forman_q90','forman_mean','bridge_edge_share')},
 'kernel_sph':{k:identity[k] for k in ('kernel_sph_min','kernel_sph_max','kernel_sph_mean')},
 'kernel_weight_mean':identity['kernel_weight_mean'],'beta_plus':identity['beta_plus']},indent=2))
