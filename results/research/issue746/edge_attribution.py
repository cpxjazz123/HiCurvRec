"""Issue #746: edge-level white-box attribution, K_geo v2 vs #579 double kernel."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v2_rq'))
import graphwedge as GW, graphcoord as GC, curvdiff as CD
import geokernel_v2 as K2
# Load #579 source modules from its immutable run snapshot.
S579=ROOT/'results/stage2_RQ-VAE/_runs/stage2_8926de762d48411b8328da35fb27f91a/TIGER_2018_graphwedge_riccisigned_v3_rq/src'
sys.path.insert(0,str(S579))
def load(name):
    spec=importlib.util.spec_from_file_location('i579_'+name,S579/(name+'.py')); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
CK=load('riccikernel'); ZD=load('zero_diag'); GC579=load('graphcoord'); GW579=load('graphwedge')
adj=GC.load_adjacency(); a=GW.motif_matrix(adj)[0]
cal2=K2.load_calibration(); id2=K2.load_identity()
_,_,b2=K2._edge_block_distances(a,cal2)
k2=K2.kernel_value(b2,np.asarray(id2['sigmas']),np.asarray(cal2['curvatures']),float(cal2['gain']))
cal579=CK.load_calibration(); id579=json.loads((ROOT/'results/research/issue579/graphwedge_target_identity.json').read_text())
full,blocks=CK._edge_distances(a,cal579); c=cal579['curvatures']
pos=c>0; dpos=np.sqrt(np.maximum((blocks[:,pos]**2).sum(axis=1),0.0))
hyp=CK._kernel_pair(full,CK.kernel_gates(c,cal579['gain'])['beta_minus'],(id579['sigma_fine'],id579['sigma_coarse']),lower_one=False)
sph=CK._kernel_pair(dpos,CK.kernel_gates(c,cal579['gain'])['beta_plus'],(id579['positive_sigma_fine'],id579['positive_sigma_coarse']),lower_one=True)
k579=hyp*sph
assert k2.shape==k579.shape
pear=float(pearsonr(k2,k579).statistic); spear=float(spearmanr(k2,k579).statistic)
A=(k579>1.0)&(k2<0.5); B=(k579<0.5)&(k2>1.0)
# Non-saturation / plateau diagnostics on v2 and #579.
def plateau(k): return float(np.mean(np.abs(np.diff(np.sort(k)))<1e-9)) if len(k)>1 else 0.0
report={
 'schema':'genrec.issue746.edge_attribution/1',
 'edges':int(len(k2)),
 'pearson':pear,'spearman':spear,
 'k2':{'min':float(k2.min()),'q05':float(np.quantile(k2,.05)),'q25':float(np.quantile(k2,.25)),'mean':float(k2.mean()),'q75':float(np.quantile(k2,.75)),'max':float(k2.max())},
 'k579':{'min':float(k579.min()),'q05':float(np.quantile(k579,.05)),'q25':float(np.quantile(k579,.25)),'mean':float(k579.mean()),'q75':float(np.quantile(k579,.75)),'max':float(k579.max())},
 'divergence':{
   'A_579_enhances_744_decays':{'count':int(A.sum()),'share':float(A.mean())},
   'B_579_decays_744_enhances':{'count':int(B.sum()),'share':float(B.mean())},
   'both_enhance':{'count':int(((k579>1)&(k2>1)).sum()),'share':float(((k579>1)&(k2>1)).mean())},
   'both_decay':{'count':int(((k579<1)&(k2<1)).sum()),'share':float(((k579<1)&(k2<1)).mean())},
   'sign_agreement':float(np.mean(np.sign(k2-1)==np.sign(k579-1)))},
 'block_medians':{'v2':np.median(b2,axis=0).tolist(),'579':np.median(blocks,axis=0).tolist()},
 'attention':{
   'A_block0_abs_median':float(np.median(np.abs(b2[A,0]))) if A.any() else None,
   'A_block123_abs_median':float(np.median(np.abs(b2[A,1:]))) if A.any() else None,
   'B_block0_abs_median':float(np.median(np.abs(b2[B,0]))) if B.any() else None,
   'B_block123_abs_median':float(np.median(np.abs(b2[B,1:]))) if B.any() else None},
 'saturation':{'v2_sorted_step_zero_share':plateau(k2),'579_sorted_step_zero_share':plateau(k579)},
 'v2_formula':'S=(1-mean(r^2))+0.2*sum(w(1-r^2)); K=exp(g*tanh(S)*(2.5-1.5*tanh(4S)))',
 'v2_identity':str(ROOT/'results/research/issue744/graphwedge_geokernel_v2_identity.json'),
 '579_identity':str(ROOT/'results/research/issue579/graphwedge_target_identity.json'),
}
out=ROOT/'results/research/issue746/EDGE_ATTRIBUTION.json'; out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
