import json,sys
from pathlib import Path
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'tools/research/stage2/contract.py').is_file()); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphm4_unified_rq'; sys.path.insert(0,str(TREE))
import graphcoord as GC, unified_kernel as UK
a=GC.load_adjacency(ROOT.joinpath(*GC.GRAPH_REL)); ids=np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)),dtype=np.int64)
cal=UK.load_calibration(); arr,ident=UK.build_target(a,ids,calibration=cal); t,ip=UK.save_target(arr,ident)
print(json.dumps({'target':str(t),'sha':UK._sha256(t),'digest':str(arr['content_digest']),'valid':int(np.asarray(arr['valid']).sum()),'curvatures':ident['curvatures'],'sigmas':ident['sigmas'],'gain':ident['gain'],'kernel_min':ident['kernel_min'],'kernel_max':ident['kernel_max'],'kernel_mean':ident['kernel_mean'],'enhanced_share':ident['enhanced_share'],'damped_share':ident['damped_share']},indent=2))
