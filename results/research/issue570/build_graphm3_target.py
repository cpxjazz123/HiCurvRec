from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
TREE = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE)); sys.path.insert(0, str(TREE / "stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_rq"))
import riccikernel_m3 as CK, graphcoord as GC, graphm3 as GM3
def main():
 graph=GC.load_adjacency(GC.repo_root().joinpath(*GC.GRAPH_REL)); ids=np.load(GC.repo_root().joinpath(*GC.ITEMS_REL)); cal=CK.load_calibration(); arrays,ident=CK.build_target(graph,ids,calibration=cal); target,ip=CK.save_target(arrays,ident); print(json.dumps({'target':str(target),'target_sha256':CK._sha256(target),'identity':str(ip),'valid':int(np.asarray(arrays['valid']).sum()),'curvatures':cal['curvatures'].tolist(),'gain':ident['gain'],'beta_minus':ident['beta_minus'],'beta_plus':ident['beta_plus'],'sigma_fine':ident['sigma_fine'],'sigma_coarse':ident['sigma_coarse'],'kernel_hyp_min':ident['kernel_hyp_min'],'kernel_hyp_max':ident['kernel_hyp_max'],'kernel_sph_min':ident['kernel_sph_min'],'kernel_sph_max':ident['kernel_sph_max'],'kernel_weight_min':ident['kernel_weight_min'],'kernel_weight_max':ident['kernel_weight_max'],'kernel_weight_mean':ident['kernel_weight_mean'],'motif_edges':ident['motif_edges']},indent=2))
if __name__=='__main__': main()
