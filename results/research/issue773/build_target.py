import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq'; sys.path.insert(0,str(TREE))
import graphcoord as GC, graphffl as GF, geokernel_ffl as K
graph=GF.load_forward(ROOT.joinpath(*GF.FORWARD_REL)); ids=np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)),dtype=np.int64)
cal=K.load_calibration(); a,i=K.build_target(graph,ids,calibration=cal); t,ip=K.save_target(a,i)
print(json.dumps({'target':str(t),'sha':K._sha256(t),'digest':str(a['content_digest']),'valid':int(np.asarray(a['valid']).sum()),'curvatures':i['curvatures'],'sigmas':i['sigmas'],'gain':i['gain'],'asymmetric_edges':i['asymmetric_edges'],'kernel_min':i['kernel_min'],'kernel_max':i['kernel_max'],'kernel_mean':i['kernel_mean'],'enhanced_share':i['enhanced_share'],'damped_share':i['damped_share']},indent=2))
