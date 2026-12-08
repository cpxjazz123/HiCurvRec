"""Issue #918: does degenerate-subspace canonicalisation remove the 0.281 drift?"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
V4 = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_v4_rq"
V28 = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_v28_rq"
B579 = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_riccisigned_v3_rq"
sys.path.insert(0, str(V4)); sys.path.insert(0, str(V28)); sys.path.insert(0, str(B579))
import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402
import zero_diag as ZD  # noqa: E402
import geokernel_v4 as K4  # noqa: E402
import geokernel_v28_wedge as K28  # noqa: E402
import riccikernel as R  # noqa: E402

DEGENERATE_RTOL = 0.01


def canonical_svd(matrix, rank: int = 32, seed: int = 42) -> np.ndarray:
    from scipy.sparse.linalg import svds
    m = matrix if sparse.issparse(matrix) else sparse.csr_matrix(np.asarray(matrix))
    n = m.shape[0]
    rank = int(rank)
    k = min(n - 1, max(rank + 8, 2 * rank))
    rng = np.random.default_rng(int(seed))
    u, s, _ = svds(m.astype(np.float64), k=k, which="LM", v0=rng.standard_normal(n),
                   tol=1e-10, maxiter=10000)
    order = np.argsort(s)[::-1]
    u, s = u[:, order], s[order]
    groups, begin = [], 0
    for i in range(1, len(s)):
        if s[i - 1] - s[i] <= DEGENERATE_RTOL * max(s[i - 1], 1e-12):
            continue
        groups.append((begin, i)); begin = i
    groups.append((begin, len(s)))
    idx = np.arange(n, dtype=np.float64)
    proj = 1.0 + 0.5 * np.sin(2.0 * np.pi * idx / max(n, 1))
    for lo, hi in groups:
        block = u[:, lo:hi]
        if hi - lo > 1:
            gram = block.T @ (proj[:, None] * block)
            gram = 0.5 * (gram + gram.T)
            vals, vecs = np.linalg.eigh(gram)
            block = block @ vecs[:, np.argsort(vals)[::-1]]
        for col in range(block.shape[1]):
            piv = int(np.argmax(np.abs(block[:, col])))
            if block[piv, col] < 0.0:
                block[:, col] *= -1.0
        u[:, lo:hi] = block
    return (u * s[None, :])[:, :rank]


def sign_aligned_mean_abs(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    total = 0.0
    for k in range(a.shape[1]):
        d1 = float(np.abs(a[:, k] - b[:, k]).mean())
        d2 = float(np.abs(a[:, k] + b[:, k]).mean())
        total += min(d1, d2)
    return total / a.shape[1]


def procrustes(a, b):
    ac = a - a.mean(0, keepdims=True); bc = b - b.mean(0, keepdims=True)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    u, s, vt = np.linalg.svd(bc.T @ ac, full_matrices=False)
    fit = (s.sum() / nb ** 2) * bc @ (u @ vt)
    return float(np.linalg.norm(ac - fit) / na)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def main():
    graph = GW.load_undirected(ROOT.joinpath(*GW.GRAPH_REL))
    ids = np.asarray(np.load(ROOT.joinpath(*GC.ITEMS_REL)), dtype=np.int64)
    a = GW.motif_matrix(graph)[0]
    out = {"schema": "genrec.issue918.stability/1"}
    targets = {}

    def adj_from(kernel, cal_loader):
        cal = cal_loader()
        rows, cols, blocks = kernel._edge_block_distances(a, cal) if hasattr(kernel, "_edge_block_distances") else (None, None, None)
        if blocks is None:
            raise RuntimeError("kernel lacks _edge_block_distances")
        sig = tuple(float(np.quantile(blocks[:, k], .5)) for k in range(kernel.BLOCKS))
        w = kernel.kernel_value(blocks, sig, cal["curvatures"], cal["gain"])
        adj = a.copy().astype(np.float64); adj.data = adj.data * w
        adj.setdiag(0.0); adj.eliminate_zeros()
        return ((adj + adj.T) * 0.5).tocsr()

    cal4 = K4.load_calibration()
    rows, cols, blocks4 = K4._edge_block_distances(a, cal4)
    sig4 = tuple(float(np.quantile(blocks4[:, k], .5)) for k in range(K4.CD.BLOCKS))
    w4 = K4.kernel_value(blocks4, sig4, cal4["curvatures"], cal4["gain"])
    adj4 = a.copy().astype(np.float64); adj4.data = adj4.data * w4
    adj4.setdiag(0.0); adj4.eliminate_zeros(); adj4 = ((adj4 + adj4.T) * 0.5).tocsr()

    cal28 = K28.load_calibration()
    rows, cols, blocks28 = K28._edge_block_distances(a, cal28)
    sig28 = tuple(float(np.quantile(blocks28[:, k], .5)) for k in range(K28.BLOCKS))
    w28 = K28.kernel_value(blocks28, sig28, cal28["curvatures"], cal28["gain"])
    adj28 = a.copy().astype(np.float64); adj28.data = adj28.data * w28
    adj28.setdiag(0.0); adj28.eliminate_zeros(); adj28 = ((adj28 + adj28.T) * 0.5).tocsr()

    cal579 = R.load_calibration()
    adj579 = R.kernel_adjacency(a, cal579["curvatures"], cal579["raw"], cal579["block_scales"], gain=cal579["gain"])
    adj579 = sparse.csr_matrix(adj579).astype(np.float64)

    stock = GC.truncated_svd
    for name, adj in (("v4", adj4), ("v28", adj28), ("b579", adj579)):
        for mode, fn in (("stock", stock), ("canonical", canonical_svd)):
            GC.truncated_svd = fn
            arrays = ZD.build_arrays(adj, ids, seed=42, rank=32)[0]
            targets[f"{name}_{mode}"] = {k: np.asarray(arrays[k]) for k in ("coords", "raw", "valid")}
    GC.truncated_svd = stock

    def compare(x, y):
        vx = np.asarray(targets[x]["valid"], bool); vy = np.asarray(targets[y]["valid"], bool)
        m = vx & vy
        return {"shared": int(m.sum()),
                "sign_aligned_mean_abs": sign_aligned_mean_abs(targets[x]["coords"][m], targets[y]["coords"][m]),
                "procrustes": procrustes(targets[y]["coords"][m], targets[x]["coords"][m])}

    for x in ("v4_stock", "v4_canonical", "v28_stock", "v28_canonical"):
        out[f"{x}_vs_b579"] = compare(x, "b579_stock")
    out["v4_stock_vs_v4_canonical"] = compare("v4_stock", "v4_canonical")
    out["v28_stock_vs_v28_canonical"] = compare("v28_stock", "v28_canonical")
    # Reproduce the stored targets.
    v4file = load(ROOT / "results/research/issue749/graphwedge_geokernel_v4_coords.npz")
    v28file = load(ROOT / "results/research/issue900/graphwedge_geokernel_v28_coords.npz")
    for name, f in (("v4", v4file), ("v28", v28file)):
        m = np.asarray(targets[f"{name}_stock"]["valid"], bool) & np.asarray(f["valid"], bool)
        out[f"{name}_stock_reproduces_file"] = {
            "max_abs": float(np.abs(targets[f"{name}_stock"]["coords"][m] - np.asarray(f["coords"], float)[m]).max())}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
