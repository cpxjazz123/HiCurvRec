from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphrecip_v49_heatkernel_rq'; sys.path.insert(0,str(TREE))
import graphrecip as GR, heatkernel as HK
def main():
 graph=GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL)); ids=np.asarray(np.load(ROOT.joinpath(*GR.GC.ITEMS_REL),allow_pickle=False),dtype=np.int64)
 t=time.time(); arrays,identity=HK.build_target(graph,ids); print('build_seconds',time.time()-t,flush=True)
 target,ident=HK.save_target(arrays,identity); print('target',target.relative_to(ROOT)); print('identity',ident.relative_to(ROOT)); print('sha',HK._sha256(target)); print('digest',str(np.asarray(arrays['content_digest']).item())); print('valid',int(np.asarray(arrays['valid']).sum())); print('gate',identity['gate'],'kappa_mean',identity.get('mean_abs_edge_curvature'),'t',identity.get('heat_time'),'eig',identity.get('lambda_min'),identity.get('lambda_max'),'w',identity.get('weight_min'),identity.get('weight_max'))
if __name__=='__main__': main()
