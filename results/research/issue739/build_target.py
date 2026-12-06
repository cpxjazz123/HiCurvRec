from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'tools/research/stage2/contract.py').is_file())
TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_unified_rq'; sys.path.insert(0,str(TREE))
import graphwedge as GW, graphcoord as GC, unified_kernel as UK
def main():
 g=GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL)); ids=np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)),dtype=np.int64)
 cal=UK.load_calibration(); a,i=UK.build_target(g,ids,calibration=cal); t,ip=UK.save_target(a,i)
 print(json.dumps({'target':str(t),'sha':UK._sha256(t),'identity':str(ip),'digest':str(a['content_digest']),'valid':int(np.asarray(a['valid']).sum()),'curvatures':i['curvatures'],'sigmas':i['sigmas'],'gain':i['gain'],'kernel_min':i['kernel_min'],'kernel_q50':i['kernel_q50'],'kernel_max':i['kernel_max'],'kernel_mean':i['kernel_mean'],'enhanced_share':i['enhanced_share'],'damped_share':i['damped_share']},indent=2))
if __name__=='__main__': main()
