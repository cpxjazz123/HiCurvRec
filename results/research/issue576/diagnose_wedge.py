from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import svds, LinearOperator
TREE = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
sys.path.insert(0, str(TREE / 'stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_v2_rq'))
import graphcoord as GC
import graphwedge as GW

def proj_factory(labels, phi, ncomp):
    def proj(v):
        coeff = np.bincount(labels, weights=phi * v, minlength=ncomp)
        return phi * coeff[labels]
    return proj

def main():
    graph = GC.load_adjacency(GC.repo_root().joinpath(*GC.GRAPH_REL))
    a, w, s, g, degree = GW.motif_matrix(graph)
    ncomp, labels = connected_components(a, directed=False)
    sizes = np.bincount(labels, minlength=ncomp)
    sum_d = np.bincount(labels, weights=degree, minlength=ncomp)
    phi = np.zeros(a.shape[0], dtype=np.float64)
    nz = sum_d[labels] > 0
    phi[nz] = np.sqrt(degree[nz] / sum_d[labels[nz]])
    proj = proj_factory(labels, phi, ncomp)
    def mv(v):
        v = np.asarray(v, dtype=np.float64).ravel()
        q = v - proj(v)
        out = g @ q
        return out - proj(out)
    Aop = LinearOperator(g.shape, matvec=mv, rmatvec=mv, dtype=np.float64)
    v0 = np.random.default_rng(42).standard_normal(a.shape[0])
    u0, s0, _ = svds(g.astype(np.float64), k=32, which='LM', v0=v0, tol=1e-10, maxiter=10000)
    u, s1, _ = svds(Aop, k=32, which='LM', v0=v0, tol=1e-10, maxiter=10000)
    s0 = np.sort(s0)[::-1]; s1 = np.sort(s1)[::-1]
    out = {
        'nodes': int(a.shape[0]), 'motif_edges': int(a.nnz), 'components': int(ncomp),
        'component_size_counts': {str(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
        'plain_top': s0[:12].tolist(), 'deflated_top': s1[:12].tolist(),
        'phi_norm_error_max': float(np.max(np.abs(Aop @ phi))),
    }
    print(json.dumps(out, indent=2))
    (TREE / 'results/research/issue576/diagnosis_spectrum_wedge.json').write_text(json.dumps(out, indent=2) + '\n')

if __name__ == '__main__':
    main()
