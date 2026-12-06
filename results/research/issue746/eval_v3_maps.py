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
a=GW.motif_matrix(GC.load_adjacency())[0]; _,_,b=K2._edge_block_distances(a,cal2); c=np.asarray(cal2['curvatures']); g=float(cal2['gain']); sig=np.asarray(id2['sigmas']); r=(b/sig)**2
full,blocks=CK._edge_distances(a,cal579); q25=float(np.quantile(full,.25)); q50=float(np.quantile(full,.50)); D=np.sqrt((b*b).sum(1)); S_abs=1-D/q25; S_norm=1-r.mean(1); w=np.abs(c)/np.abs(c).sum(); S_local=(w*(1-r)).sum(1)
gates=CK.kernel_gates(c,cal579['gain']); pos=c>0; dpos=np.sqrt(np.maximum((blocks[:,pos]**2).sum(1),0)); hyp=CK._kernel_pair(full,gates['beta_minus'],(id579['sigma_fine'],id579['sigma_coarse']),lower_one=False); sph=CK._kernel_pair(dpos,gates['beta_plus'],(id579['positive_sigma_fine'],id579['positive_sigma_coarse']),lower_one=True); k579=hyp*sph
def f(z): return np.where(z>=0,z/(1+z/0.5),z/(1-z/4.5))
def stats(z,name):
 k=np.exp(np.clip(g*f(z),-3,0.5)); print(name,'pear',round(float(pearsonr(k,k579).statistic),5),'spear',round(float(spearmanr(k,k579).statistic),5),'range',round(float(k.min()),5),round(float(k.max()),5),'mean',round(float(k.mean()),5),'sign',round(float(np.mean(np.sign(k-1)==np.sign(k579-1))),5)); return k
Z2=2*(1-(D/q25)**2)
for name,z in [('sq',Z2),('sq+.1loc',Z2+.1*S_local),('sq+.25norm',Z2+.25*S_norm),('sq+.25norm+.1loc',Z2+.25*S_norm+.1*S_local),('sq+.5norm+.2loc',Z2+.5*S_norm+.2*S_local),('sq+v2S/4',Z2+.25*(S_norm+.2*S_local))]:
 k=stats(z,name)
print('q25,q50',q25,q50,'g',g)
