import sys, time, json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
T=Path('stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq').resolve(); sys.path.insert(0,str(T))
import geokernel_v23_recip as K, graphrecip as GR, zero_diag as ZD
cal=K.load_calibration()
g=GR.load_forward(Path('assets/behavior_graph_2018/forward.npz'))
ids=np.asarray(cal['item_ids'],dtype=np.int64)
a=GR.reciprocal_adjacency(g); rows,cols,blocks=K._edge_block_distances(a,cal)
sig=tuple(float(np.quantile(blocks[:,k],0.5)) for k in range(4))
out,w=K.weighted_adjacency(a,blocks,sig,cal['curvatures'],0.01)
_,G,degree=ZD.zero_diag_diffusion_matrix(out)
valid=degree>0
print('n',G.shape[0],'nnz',G.nnz,'valid',int(valid.sum()),'dense_mb',round((valid.sum()**2*8)/2**20,1))
v0=np.random.default_rng(42).standard_normal(G.shape[0])
for solver in ('arpack','propack','lobpcg'):
    t=time.time()
    try:
        u,s,_=svds(G.astype(np.float64),k=32,which='LM',v0=v0,tol=1e-10,maxiter=10000,solver=solver)
        print(solver,'OK',round(time.time()-t,2),'s min_s',float(s.min()),'max_s',float(s.max()))
    except Exception as e:
        print(solver,'FAIL',round(time.time()-t,2),'s',type(e).__name__,str(e)[:120])
sub=G[valid][:,valid].toarray(); t=time.time()
u,s,vt=np.linalg.svd(sub,full_matrices=False)
print('dense OK',round(time.time()-t,2),'s shape',u.shape,'s32',float(s[31]),'finite',bool(np.isfinite(u[:,:32]).all()))
