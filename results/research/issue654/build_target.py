from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_selftune_rq'; sys.path.insert(0,str(TREE))
import riccikernel as K
graph=K.GC.load_adjacency(K.GC.repo_root().joinpath(*K.GC.GRAPH_REL))
ids=np.asarray(np.load(K.GC.repo_root().joinpath(*K.GC.ITEMS_REL),allow_pickle=False),dtype=np.int64)
arrays,identity=K.build_target(graph,ids,calibration=K.load_calibration())
target,ident=K.save_target(arrays,identity,target_path=ROOT/'results/research/issue654/graphwedge_selftune_coords.npz',identity_path=ROOT/'results/research/issue654/graphwedge_selftune_identity.json')
print(json.dumps({'target':str(target),'sha256':K._sha256(target),'identity':str(ident),
 'sigma_full':{k:identity[k] for k in ('sigma_full_q10','sigma_full_q50','sigma_full_q90','sigma_full_mean')},
 'sigma_pos':{k:identity[k] for k in ('sigma_pos_q10','sigma_pos_q50','sigma_pos_q90','sigma_pos_mean')},
 'fallback':{k:identity[k] for k in ('fallback_share_full','fallback_share_pos')},
 'rho':{k:identity[k] for k in ('rho_full','rho_pos')},
 'kernel_sph':{k:identity[k] for k in ('kernel_sph_min','kernel_sph_max','kernel_sph_mean')},
 'kernel_weight_mean':identity['kernel_weight_mean'],'beta_plus':identity['beta_plus']},indent=2))
