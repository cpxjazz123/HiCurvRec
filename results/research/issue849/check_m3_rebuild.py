"""Check whether the m3 tree's own builder reproduces the frozen issue839 target."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
import zero_diag as ZD
import graphcoord as GC
import geokernel_v23_m3 as GK
import graphm3 as GM3

cal = GK.load_calibration()
graph = GC.load_adjacency()
ids = np.load(REPO / "assets/behavior_graph_2018/item_ids.npy")
a = GM3.triangle_adjacency(graph)
rows, cols, blocks = GK._edge_block_distances(a, cal)
sig = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.CD.BLOCKS))
out, w = GK.weighted_adjacency(a, blocks, sig, cal["curvatures"], float(cal["gain"]))
arrays, diag = ZD.build_arrays(out, ids.astype(np.int64))
frozen = np.load(REPO / "results/research/issue839/graphm3_geokernel_v23_coords.npz")
fc = np.asarray(frozen["coords"], dtype=np.float64)
fv = np.asarray(frozen["valid"], dtype=bool)
ours = np.asarray(arrays["coords"], dtype=np.float64)
ours_valid = np.asarray(arrays["valid"], dtype=bool)
m = fv & ours_valid
print("valid ours/frozen", int(ours_valid.sum()), int(fv.sum()), int(m.sum()))
print("max_abs_diff", float(np.abs(ours - fc)[m].max()))
u, _, vt = np.linalg.svd(ours[m].T @ fc[m], full_matrices=False)
res = np.linalg.norm(fc[m] - ours[m] @ (u @ vt)) / max(np.linalg.norm(fc[m]), 1e-12)
print("procrustes", float(res))
# compare exported adjacency to this rebuild
z = np.load(REPO / "results/research/issue849/adj_m3.npz", allow_pickle=False)
meta = json.loads(str(z["meta"]))
ex = sparse.csr_matrix((z["data"], (z["rows"], z["cols"])), shape=tuple(meta["shape"]))
print("adj nnz", ex.nnz, out.nnz, "diff nnz", (ex - out).nnz, "max", float(np.abs((ex - out).data).max()) if (ex - out).nnz else 0.0)
print("sigmas", sig, "identity sigmas", json.load(open(REPO / "results/research/issue839/graphm3_geokernel_v23_identity.json"))["sigmas"])
print("lead diff", float(np.abs(out.data - ex.data).max()) if out.nnz == ex.nnz else -1.0)
