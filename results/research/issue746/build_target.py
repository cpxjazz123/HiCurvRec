import json,sys
from pathlib import Path
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'tools/research/stage2/contract.py').is_file()); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v3_rq'; sys.path.insert(0,str(TREE))
import graphwedge as GW, graphcoord as GC, geokernel_v3 as K
g=GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL)); ids=np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)),dtype=np.int64)
cal=K.load_calibration(); a,i=K.build_target(g,ids,calibration=cal); t,ip=K.save_target(a,i)
print(json.dumps({'target':str(t),'sha':K._sha256(t),'digest':str(a['content_digest']),'valid':int(np.asarray(a['valid']).sum()),'curvatures':i['curvatures'],'weights':i['weights'],'sigmas':i['sigmas'],'gain':i['gain'],'kernel_min':i['kernel_min'],'kernel_max':i['kernel_max'],'kernel_mean':i['kernel_mean'],'enhanced_share':i['enhanced_share'],'damped_share':i['damped_share']},indent=2))
