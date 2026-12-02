"""Build GraphCoord target on a curvature-reweighted training graph."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO/'stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq'))
import graphcoord as G
OUT=REPO/'results/research/curvature_gain/graph_coords_prune.npz'
CURV=REPO/'results/research/issue397/curvature_targets.npz'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    base=G.load_adjacency()
    with np.load(CURV) as d:
        i=d['edge_i']; j=d['edge_j']; w=d['edge_w'].astype(np.float64); k=d['edge_curvature'].astype(np.float64)
    cut=np.quantile(k,0.75); keep=k<cut; weights=w[keep]
    i=i[keep]; j=j[keep]
    adj=sparse.coo_matrix((weights,(i,j)),shape=base.shape).tocsr()
    adj=adj+adj.T
    arrays=G.build_arrays(adj, np.arange(base.shape[0]), seed=G.SEED, rank=G.RANK)
    G.save_arrays(OUT, arrays)
    meta={'schema':'genrec.curvature_gain.target/1','graph_sha256':G.GRAPH_SHA256,
          'curvature_sha256':sha(CURV),'edge_rule':'keep edges with kappa < q75; weights=edge_w[keep]','weight_source':'edge_w',
          'target_sha256':sha(OUT),'coverage':float(arrays['valid'].mean()),
          'rank':int(G.RANK),'seed':int(G.SEED)}
    (OUT.with_suffix('.json')).write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
