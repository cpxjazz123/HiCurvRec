"""Issue #751: SVD gap / subspace / layout audit for v4 vs #579."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v4_rq'))
import graphwedge as GW, graphcoord as GC, geokernel_v4 as K4, zero_diag as Z4
S579=ROOT/'results/stage2_RQ-VAE/_runs/stage2_8926de762d48411b8328da35fb27f91a/TIGER_2018_graphwedge_riccisigned_v3_rq/src'
sys.path.insert(0,str(S579))
def load(n):
    s=importlib.util.spec_from_file_location('i579_'+n,S579/(n+'.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
CK=load('riccikernel'); cal4=K4.load_calibration(); cal579=CK.load_calibration(); a=GW.motif_matrix(GC.load_adjacency())[0]
_,_,b=K4._edge_block_distances(a,cal4); id4=json.loads((ROOT/'results/research/issue749/graphwedge_geokernel_v4_identity.json').read_text()); w4=K4.kernel_value(b,np.asarray(id4['sigmas']),cal4['curvatures'],cal4['gain'])
o4=a.copy(); o4.data=np.asarray(o4.data)*w4; o4=((o4+o4.T)*0.5).tocsr(); o4.eliminate_zeros()
o579=CK.kernel_adjacency(a,cal579['curvatures'],cal579['raw'],cal579['block_scales'],gain=cal579['gain'])
print('kernel nnz',o4.nnz,o579.nnz)
diff=(o4-o579).tocsr(); ad=np.abs(diff.data)
print('sym diff max/mean',float(ad.max()),float(ad.mean()))
g4=Z4.zero_diag_diffusion_matrix(o4)[1]; g579=Z4.zero_diag_diffusion_matrix(o579)[1]
from scipy.sparse.linalg import svds
v0=np.random.default_rng(42).standard_normal(g4.shape[0])
def us(g,k=40):
    u,s,_=svds(g.astype(np.float64),k=k,which='LM',v0=v0,tol=1e-10,maxiter=10000); o=np.argsort(s)[::-1]; return u[:,o],s[o]
u4,s4=us(g4); u579,s579=us(g579)
cos=np.linalg.svd(u4[:,:32].T@u579[:,:32],compute_uv=False)
layout={}
for arm,gen in [('TIGER_2018_graphwedge_geokernel_v4_rq','Dec-06-2026_19-23-21'),('TIGER_2018_graphwedge_riccisigned_v3_rq','Dec-04-2026_04-31-37')]:
    p=ROOT/'results/stage3_T5Train'/arm/'logs/Amazon_2018_Instruments'/gen/'test_final.json'
    d=json.loads(p.read_text()); layout[arm]={'batch_size':d['stage3_input_config']['batch_size'],'world_size':d['stage3_world_size'],'global_batch':d['stage3_input_config']['batch_size']*d['stage3_world_size']}
report={'schema':'genrec.issue751.svd_diagnostics/1','edges':int(o4.nnz),'sym_kernel_diff':{'max':float(ad.max()),'mean':float(ad.mean())},
 'singular_values':{'v4':s4[:12].tolist(),'579':s579[:12].tolist()},'gaps':{'v4':np.diff(s4[:12]).tolist(),'579':np.diff(s579[:12]).tolist()},
 'min_relative_gap_top12':float(min(np.min(np.abs(np.diff(s4[:12]))/s4[1:12]),np.min(np.abs(np.diff(s579[:12]))/s579[1:12]))),
 'principal_cosine':{'min':float(cos.min()),'median':float(np.median(cos)),'first8':cos[:8].tolist()},
 'layout':layout,'layout_equal':layout['TIGER_2018_graphwedge_geokernel_v4_rq']==layout['TIGER_2018_graphwedge_riccisigned_v3_rq']}
out=ROOT/'results/research/issue751/SVD_DIAGNOSTICS.json'; out.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
