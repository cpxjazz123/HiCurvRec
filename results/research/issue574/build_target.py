from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
TREE=next(p for p in Path(__file__).resolve().parents if (p/'tools/research/stage2/contract.py').is_file()); sys.path.insert(0,str(TREE)); sys.path.insert(0,str(TREE/'stage2_RQ-VAE/TIGER_2018_graphwedge_rankricci_rq'))
import riccikernel as CK, graphcoord as GC, graphwedge as GW
def main():
 g=GW.load_undirected(CK.repo_root().joinpath(*GW.GRAPH_REL)); ids=np.load(CK.repo_root().joinpath(*GC.ITEMS_REL)); cal=CK.load_calibration(); a,i=CK.build_target(g,ids,calibration=cal); t,ip=CK.save_target(a,i); print(json.dumps({'target':str(t),'sha':CK._sha256(t),'identity':str(ip),'valid':int(np.asarray(a['valid']).sum()),'gain':i['gain'],'gain_rank':i['gain_rank'],'rank_factor':i['rank_factor'],'curvatures_effective':i['curvatures_effective'],'beta_minus':i['beta_minus'],'beta_plus':i['beta_plus'],'kernel_weight_min':i['kernel_weight_min'],'kernel_weight_max':i['kernel_weight_max'],'kernel_weight_mean':i['kernel_weight_mean']},indent=2))
if __name__=='__main__': main()
