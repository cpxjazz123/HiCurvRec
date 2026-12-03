from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

TREE = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
sys.path.insert(0, str(TREE / 'stage2_RQ-VAE/TIGER_2018_graphm3_rankricci_rq'))
sys.path.insert(0, str(TREE / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq'))
import graphcoord as GC
import graphm3 as GM3

def explicit_zero(g):
    diag = np.asarray(g.diagonal())
    return (g - sparse.diags(diag, format='csr')).tocsr(), diag

def main():
    a = sparse.csr_matrix((np.ones(6), ([0,1,1,2,2,0],[1,0,2,1,0,2])), shape=(3,3))
    _, g, _ = GC.diffusion_matrix(a)
    gz, diag = explicit_zero(g)
    out = {'k3': {'diag': diag.tolist(), 'max_diag': float(np.max(np.abs(g.diagonal()))),
                  'before_top': np.sort(svds(g.astype(float), k=2, which='LM', v0=np.ones(3), tol=1e-12, maxiter=10000)[1])[::-1].tolist(),
                  'after_top': np.sort(svds(gz.astype(float), k=2, which='LM', v0=np.ones(3), tol=1e-12, maxiter=10000)[1])[::-1].tolist(),
                  'g_rowsum': np.asarray(g.sum(1)).ravel().tolist()}}
    graph = GC.load_adjacency(GC.repo_root().joinpath(*GC.GRAPH_REL)); ids = np.load(GC.repo_root().joinpath(*GC.ITEMS_REL))
    for name, mod, motif in [('m3', GM3, GM3.triangle_adjacency), ('wedge', __import__('graphwedge'), lambda x: __import__('graphwedge').motif_matrix(x)[0])]:
        a = motif(graph)
        _, g, d = GC.diffusion_matrix(a)
        diag = np.asarray(g.diagonal())
        gz, _ = explicit_zero(g)
        v0 = np.random.default_rng(42).standard_normal(a.shape[0])
        top = np.sort(svds(gz.astype(float), k=32, which='LM', v0=v0, tol=1e-10, maxiter=10000)[1])[::-1]
        out[name] = {'nodes': int(a.shape[0]), 'nnz': int(a.nnz),
                     'diag_max': float(np.max(np.abs(diag))), 'diag_nonzero': int(np.count_nonzero(diag)),
                     'g_equal_explicit_zero': bool((g - gz).nnz == 0),
                     'top10': top[:10].tolist()}
    z = np.load(TREE / 'results/research/issue488/motif_tri_coords.npz', allow_pickle=True)
    ref = np.linalg.norm(z['raw'].astype(float), axis=0)
    out['ref_488_top10'] = ref[:10].tolist()
    out['m3_max_abs_vs_488'] = float(np.max(np.abs(np.asarray(out['m3']['top10']) - ref[:10])))
    print(json.dumps(out, indent=2))
    (TREE / 'results/research/issue579/diagnosis.json').write_text(json.dumps(out, indent=2) + '\n')

if __name__ == '__main__': main()
