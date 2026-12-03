from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, svds, LinearOperator

TREE = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())
sys.path.insert(0, str(TREE / 'stage2_RQ-VAE/TIGER_2018_graphm3_rankricci_rq'))
import graphcoord as GC
import graphm3 as GM3

def deflate_operator(g, phi, labels, ncomp):
    def proj(v):
        coeff = np.bincount(labels, weights=phi * v, minlength=ncomp)
        return phi * coeff[labels]
    def mv(v):
        v = np.asarray(v, dtype=np.float64).ravel()
        q = v - proj(v)
        out = g @ q
        return out - proj(out)
    n = g.shape[0]
    return LinearOperator((n, n), matvec=mv, rmatvec=mv, dtype=np.float64)

def main():
    graph = GC.load_adjacency(GC.repo_root().joinpath(*GC.GRAPH_REL))
    a = GM3.triangle_adjacency(graph)
    s, g, degree = GC.diffusion_matrix(a)
    ncomp, labels = connected_components(a, directed=False)
    sizes = np.bincount(labels, minlength=ncomp)
    edge_comps = np.bincount(labels, minlength=ncomp)[np.bincount(labels, minlength=ncomp) > 0]
    sum_d = np.bincount(labels, weights=degree, minlength=ncomp)
    phi = np.zeros(a.shape[0], dtype=np.float64)
    nz = sum_d[labels] > 0
    phi[nz] = np.sqrt(degree[nz] / sum_d[labels[nz]])
    Aop = deflate_operator(g, phi, labels, ncomp)
    w = np.sort(eigsh(g.astype(np.float64), k=40, which='LA', return_eigenvectors=False))[::-1]
    u0, s0, _ = svds(g.astype(np.float64), k=32, which='LM', v0=np.random.default_rng(42).standard_normal(a.shape[0]), tol=1e-10, maxiter=10000)
    s0 = np.sort(s0)[::-1]
    u, s1, _ = svds(Aop, k=32, which='LM', v0=np.random.default_rng(42).standard_normal(a.shape[0]), tol=1e-10, maxiter=10000)
    order = np.argsort(s1)[::-1]
    u, s1 = u[:, order], s1[order]
    ortho = np.abs(phi @ u).max()
    # #488 raw norms
    z = np.load(TREE / 'results/research/issue488/motif_tri_coords.npz', allow_pickle=True)
    ref = np.linalg.norm(z['raw'].astype(np.float64), axis=0)
    out = {
        'nodes': int(a.shape[0]), 'motif_edges': int(a.nnz), 'components': int(ncomp),
        'edge_components': int((sizes > 0).sum()),
        'largest_component': int(sizes.max()),
        'component_size_counts': {str(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
        'top_eig_1_5_count': int(np.sum(np.abs(w - 1.5) < 1e-6)),
        'top_eig': w[:12].tolist(),
        'svds_plain_top': s0[:12].tolist(),
        'svds_deflated_top': s1[:12].tolist(),
        'ref_488_top': ref[:12].tolist(),
        'phi_norm_error_max': float(np.max(np.abs(Aop @ phi))),
        'orthogonality_max': float(ortho),
        'deflated_ref_max_abs_diff': float(np.max(np.abs(s1 - ref))),
    }
    print(json.dumps(out, indent=2))
    (TREE / 'results/research/issue576/diagnosis_spectrum.json').write_text(json.dumps(out, indent=2) + '\n')

if __name__ == '__main__':
    main()
