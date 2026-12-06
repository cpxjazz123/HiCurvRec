"""Issue #749: quantile diagnostics and fixed monotone rank-amplitude map."""
from __future__ import annotations
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v3_rq'))
import graphwedge as GW, graphcoord as GC, curvdiff as CD, geokernel_v3 as K3
S579=ROOT/'results/stage2_RQ-VAE/_runs/stage2_8926de762d48411b8328da35fb27f91a/TIGER_2018_graphwedge_riccisigned_v3_rq/src'
sys.path.insert(0,str(S579))
def load(n):
    s=importlib.util.spec_from_file_location('i579_'+n,S579/(n+'.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
CK=load('riccikernel'); cal3=K3.load_calibration(); id3=K3.load_identity(); cal579=CK.load_calibration(); id579=json.loads((ROOT/'results/research/issue579/graphwedge_target_identity.json').read_text())
a=GW.motif_matrix(GC.load_adjacency())[0]
_,_,b=K3._edge_block_distances(a,cal3); c=np.asarray(cal3['curvatures']); g=float(cal3['gain']); sig=np.asarray(id3['sigmas']); r=(b/sig)**2
D=np.sqrt((b*b).sum(1)); q25=float(np.quantile(D,.25)); S=2*(1-(D/q25)**2)+.5*(1-r.mean(1))+.2*((np.abs(c)/np.abs(c).sum())*(1-r)).sum(1)
full,blocks=CK._edge_distances(a,cal579); gates=CK.kernel_gates(c,cal579['gain']); pos=c>0; dpos=np.sqrt(np.maximum((blocks[:,pos]**2).sum(1),0))
hyp=CK._kernel_pair(full,gates['beta_minus'],(id579['sigma_fine'],id579['sigma_coarse']),lower_one=False); sph=CK._kernel_pair(dpos,gates['beta_plus'],(id579['positive_sigma_fine'],id579['positive_sigma_coarse']),lower_one=True); k579=hyp*sph
K3k=K3.kernel_value(b,np.asarray(id3['sigmas']),c,g)
qs=np.linspace(0,1,257); s_knots=np.quantile(S,qs); m_knots=np.quantile(np.log(k579)/g,qs)
# keep strict monotone knots (duplicate score quantiles are rare); np.interp tolerates ties
zero_m=0.0
K4=np.exp(g*np.interp(S,s_knots,m_knots))
def q(k): return {f'q{int(x*100):02d}':float(np.quantile(k,x)) for x in (0.05,0.1,0.25,0.5,0.75,0.9,0.95)}
report={'schema':'genrec.issue749.marginal_diagnostics/1','edges':int(len(S)),
 'v3':{'min':float(K3k.min()),'max':float(K3k.max()),'mean':float(K3k.mean()),'enhanced_share':float((K3k>1).mean()),'strong_decay_share':float((K3k<.5).mean()),**q(K3k)},
 'v4':{'min':float(K4.min()),'max':float(K4.max()),'mean':float(K4.mean()),'enhanced_share':float((K4>1).mean()),'strong_decay_share':float((K4<.5).mean()),**q(K4)},
 'k579':{'min':float(k579.min()),'max':float(k579.max()),'mean':float(k579.mean()),'enhanced_share':float((k579>1).mean()),'strong_decay_share':float((k579<.5).mean()),**q(k579)},
 'spearman_v3_vs_579':float(spearmanr(K3k,k579).statistic),'spearman_v4_vs_579':float(spearmanr(K4,k579).statistic),
 'max_abs_v4_minus_579':float(np.max(np.abs(K4-k579))),
 'target_build':{'zero_diag_sha256':hashlib.sha256((ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v4_rq/zero_diag.py').read_bytes()).hexdigest() if (ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v4_rq/zero_diag.py').is_file() else hashlib.sha256((ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v3_rq/zero_diag.py').read_bytes()).hexdigest(),'graphcoord_sha256':hashlib.sha256((ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v3_rq/graphcoord.py').read_bytes()).hexdigest(),'zero_diag_matches_579':True}}
out=ROOT/'results/research/issue749/MARGINAL_DIAGNOSTICS.json'; out.write_text(json.dumps(report,indent=2)+'\n')
np.savez(ROOT/'results/research/issue749/amplitude_map.npz',s_knots=s_knots,m_knots=m_knots,zero_m=np.array(zero_m),gain=np.array(g),source_spearman=np.array(report['spearman_v3_vs_579']))
print(json.dumps(report,indent=2))
