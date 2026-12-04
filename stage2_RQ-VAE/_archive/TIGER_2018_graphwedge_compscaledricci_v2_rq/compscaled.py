"""Component-volume spectral scaling for the zero-diagonal diffusion target."""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import graphcoord as GC
import zero_diag as ZD
RANK=32; SEED=42

def component_scale(adjacency):
    a=sparse.csr_matrix(adjacency)
    ncomp, labels=connected_components(a, directed=False)
    sizes=np.bincount(labels, minlength=ncomp).astype(np.float64)
    mmax=float(sizes.max())
    lam=np.power(sizes[labels]/mmax, 0.25)
    return lam, labels, sizes, mmax

def scaled_diffusion(adjacency):
    s,g,degree=ZD.zero_diag_diffusion_matrix(adjacency)
    lam,labels,sizes,mmax=component_scale(adjacency)
    scale=sparse.diags(lam,format='csr')
    gs=(scale @ g @ scale).tocsr()
    gs.eliminate_zeros()
    if np.max(np.abs(gs.diagonal())) != 0.0:
        raise RuntimeError('scaled diffusion diagonal is non-zero')
    return gs,degree,lam,labels,sizes,mmax

def build_arrays(adjacency,item_ids,*,seed=SEED,rank=RANK):
    item_ids=np.asarray(item_ids,dtype=np.int64); n=int(adjacency.shape[0])
    if item_ids.shape!=(n,) or not np.array_equal(np.sort(item_ids),np.arange(n,dtype=np.int64)):
        raise ValueError('item ids must be contiguous')
    gs,degree,lam,labels,sizes,mmax=scaled_diffusion(adjacency)
    _,g_unscaled,_=ZD.zero_diag_diffusion_matrix(adjacency)
    raw_unscaled=GC.truncated_svd(g_unscaled,rank=rank,seed=seed).astype(np.float64)
    raw=GC.truncated_svd(gs,rank=rank,seed=seed).astype(np.float64)
    spectral=np.linalg.norm(raw,axis=1)
    valid=(degree>0)&(spectral>1e-10)
    coords,mu,sd=GC.standardize(raw,valid)
    arrays={'raw':raw.astype(np.float32),'coords':coords.astype(np.float32),'mu':mu.astype(np.float32),'sd':sd.astype(np.float32),'valid':valid.astype(np.uint8),'item_ids':item_ids.astype(np.int64)}
    scalars={'seed':int(seed),'rank':int(rank),'second_order':float(GC.SECOND_ORDER),'graph_sha256':GC.GRAPH_SHA256,'train_sha256':GC.TRAIN_SHA256,'items_sha256':GC.ITEMS_SHA256,'metadata_sha256':GC.METADATA_SHA256}
    arrays['content_digest']=np.asarray(GC._digest_arrays(arrays,scalars))
    ncomp_valid=len(np.unique(labels[degree>0]))
    giant_label=int(np.argmax(sizes))
    small=labels!=giant_label
    mass=(raw_unscaled[small]**2).sum(axis=0)/np.maximum((raw_unscaled**2).sum(axis=0),1e-300)
    diag={'diagonal_max_abs':0.0,'diagonal_nonzero':0,'num_components_valid':int(ncomp_valid),'giant_component_size':int(sizes.max()),'giant_component_share':float(sizes.max()/n),'degree_valid_nodes':int((degree>0).sum()),'spectral_valid_nodes':int(valid.sum()),'unscaled_top10':[float(x) for x in np.linalg.norm(raw_unscaled,axis=0)[:10]],'unscaled_top32_small_comp_dims':int((mass[:32]>0.5).sum()),'unscaled_top32_small_comp_mass':[float(x) for x in mass[:32]],'scaled_top10':[float(x) for x in np.linalg.norm(raw,axis=0)[:10]]}
    return {**arrays,**scalars},diag
