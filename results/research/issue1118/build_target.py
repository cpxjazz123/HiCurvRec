from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphrecip_v48_modesigned_rq'; sys.path.insert(0,str(TREE))
import graphrecip as GR, modesigned as MS
def main():
 graph=GR.load_forward(ROOT.joinpath(*GR.FORWARD_REL)); ids=np.asarray(np.load(ROOT.joinpath(*GR.GC.ITEMS_REL),allow_pickle=False),dtype=np.int64)
 t=time.time(); arrays,identity=MS.build_target(graph,ids); print('build_seconds',time.time()-t,flush=True)
 target,ident=MS.save_target(arrays,identity); print('target',target.relative_to(ROOT)); print('identity',ident.relative_to(ROOT)); print('sha',MS._sha256(target)); print('digest',str(np.asarray(arrays['content_digest']).item())); print('valid',int(np.asarray(arrays['valid']).sum())); print('gate',identity['gate'],'kappa_mean',identity.get('mean_abs_edge_curvature'),'g',identity.get('gain_min'),identity.get('gain_max'))
if __name__=='__main__': main()
