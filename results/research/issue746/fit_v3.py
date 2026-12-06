import importlib.util,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
ROOT=Path('.').resolve(); sys.path.insert(0,str(ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v2_rq'))
import graphwedge as GW,graphcoord as GC,curvdiff as CD,geokernel_v2 as K2
S579=ROOT/'results/stage2_RQ-VAE/_runs/stage2_8926de762d48411b8328da35fb27f91a/TIGER_2018_graphwedge_riccisigned_v3_rq/src'; sys.path.insert(0,str(S579))
def load(n):
 s=importlib.util.spec_from_file_location('x'+n,S579/(n+'.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
CK=load('riccikernel'); cal2=K2.load_calibration(); id2=json.loads((ROOT/'results/research/issue744/graphwedge_geokernel_v2_identity.json').read_text()); cal579=CK.load_calibration(); id579=json.loads((ROOT/'results/research/issue579/graphwedge_target_identity.json').read_text())
a=GW.motif_matrix(GC.load_adjacency())[0]
_,_,b=K2._edge_block_distances(a,cal2); c=np.asarray(cal2['curvatures']); g=float(cal2['gain']); sig=np.asarray(id2['sigmas']); r=(b/sig)**2
S_abs=1-np.sqrt((b*b).sum(1))/float(np.sqrt((sig**2).sum()))
S_norm=1-r.mean(1); w=np.abs(c)/np.abs(c).sum(); S_local=(w*(1-r)).sum(1)
full,blocks=CK._edge_distances(a,cal579); gates=CK.kernel_gates(c,cal579['gain']); pos=c>0; dpos=np.sqrt(np.maximum((blocks[:,pos]**2).sum(1),0))
hyp=CK._kernel_pair(full,gates['beta_minus'],(id579['sigma_fine'],id579['sigma_coarse']),lower_one=False); sph=CK._kernel_pair(dpos,gates['beta_plus'],(id579['positive_sigma_fine'],id579['positive_sigma_coarse']),lower_one=True); k579=hyp*sph
target=np.log(k579)/g
X=np.stack([S_abs,S_norm,S_local],1)
coef,res,rank,sv=np.linalg.lstsq(X,target,rcond=None); pred=g*(X@coef); kpred=np.exp(np.clip(pred,-3.0,0.5))
print('coef',coef.tolist(),'pearson',pearsonr(kpred,k579).statistic,'spearman',spearmanr(kpred,k579).statistic)
print('range',kpred.min(),kpred.max(),kpred.mean(),'q05',np.quantile(kpred,.05),'q95',np.quantile(kpred,.95))
# Without local, and with abs only.
for cols in ([0],[0,1],[0,1,2]):
 co,_,_,_=np.linalg.lstsq(X[:,cols],target,rcond=None); kp=np.exp(np.clip(g*(X[:,cols]@co),-3.0,0.5)); print(cols,co.tolist(),float(pearsonr(kp,k579).statistic),float(kp.min()),float(kp.max()),float(kp.mean()))
json.dump({'coefficients':coef.tolist(),'features':['S_abs','S_norm','S_local'],'feature_columns':['1-D_full/sigma_full','1-mean(r^2)','sum_k w_k(1-r_k^2)'],'clip':[-3.0,0.5],'pearson':float(pearsonr(kpred,k579).statistic),'spearman':float(spearmanr(kpred,k579).statistic),'range':[float(kpred.min()),float(kpred.max())],'mean':float(kpred.mean())},open('results/research/issue746/V3_FIT.json','w'),indent=2)
