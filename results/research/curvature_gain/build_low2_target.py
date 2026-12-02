"""GraphCoord target with curvature-selective second-order diffusion.

First order uses the frozen graph.  The second-order term ``S_low @ S_low`` only
walks through edges whose Ollivier-Ricci curvature is below the edge median,
i.e. tree-like neighbourhoods get the 2-hop shortcut while positively curved
clusters do not.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq"))
import graphcoord as G

OUT = REPO / "results/research/curvature_gain/graph_coords_low2.npz"
CURV = REPO / "results/research/issue397/curvature_targets.npz"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    base = G.load_adjacency()
    with np.load(CURV) as data:
        i = data["edge_i"].astype(np.int64)
        j = data["edge_j"].astype(np.int64)
        w = data["edge_w"].astype(np.float64)
        k = data["edge_curvature"].astype(np.float64)
    cut = float(np.median(k))
    keep = k < cut
    low = sparse.coo_matrix((w[keep], (i[keep], j[keep])), shape=base.shape).tocsr()
    low = low + low.T
    s, _, degree = G.diffusion_matrix(base)
    low_degree = np.asarray(low.sum(axis=1)).ravel()
    inv = np.zeros_like(low_degree)
    pos = low_degree > 0
    inv[pos] = 1.0 / np.sqrt(low_degree[pos])
    scale = sparse.diags(inv, format="csr")
    s_low = (scale @ low @ scale).tocsr()
    g = (s + G.SECOND_ORDER * (s_low @ s_low)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()

    valid = degree > 0
    raw = G.truncated_svd(g, rank=G.RANK, seed=G.SEED).astype(np.float64)
    coords, mu, sd = G.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": np.arange(base.shape[0], dtype=np.int64),
    }
    scalars = {
        "seed": int(G.SEED), "rank": int(G.RANK), "second_order": float(G.SECOND_ORDER),
        "graph_sha256": G.GRAPH_SHA256, "train_sha256": G.TRAIN_SHA256,
        "items_sha256": G.ITEMS_SHA256, "metadata_sha256": G.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(G._digest_arrays(arrays, scalars))
    G.save_arrays(OUT, {**arrays, **scalars})
    meta = {
        "schema": "genrec.curvature_gain.target/1",
        "graph_sha256": G.GRAPH_SHA256,
        "curvature_sha256": sha(CURV),
        "edge_rule": "second order only through edges with kappa < median(kappa); first order unchanged",
        "curvature_cut": cut,
        "low_edge_fraction": float(keep.mean()),
        "target_sha256": sha(OUT),
        "coverage": float(valid.mean()),
        "rank": int(G.RANK),
        "seed": int(G.SEED),
    }
    (OUT.with_suffix(".json")).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
