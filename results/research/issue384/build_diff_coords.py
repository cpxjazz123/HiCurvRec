"""Build the issue #384 signed diffusion-difference coordinates (S^2 - S)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_graphdiff_rq"
sys.path.insert(0, str(TREE))
import graphcoord as G

def main():
    A = G.load_adjacency(REPO.joinpath(*G.GRAPH_REL))
    S, _, degree = G.diffusion_matrix(A)
    W = (S @ S - S).tocsr()
    W.setdiag(0.0); W.eliminate_zeros()
    valid = degree > 0
    raw = G.truncated_svd(W, rank=16, seed=42)
    coords, mu, sd = G.standardize(raw, valid)
    arrays = {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
              "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
              "valid": valid.astype(np.uint8),
              "item_ids": np.arange(len(degree), dtype=np.int64)}
    scalars = {"seed": 42, "rank": 16, "second_order": 0.5,
               "graph_sha256": G.GRAPH_SHA256, "train_sha256": G.TRAIN_SHA256,
               "items_sha256": G.ITEMS_SHA256, "metadata_sha256": G.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(G._digest_arrays(arrays, scalars))
    target = REPO / "results/research/issue384/diff_coords.npz"
    G.save_arrays(target, {**arrays, **scalars})
    meta = {"schema": "genrec.issue384.diff_coords/1", "target": str(target.relative_to(REPO)),
            "target_sha256": G._sha256(target), "digest": str(arrays["content_digest"]),
            "seed": 42, "rank": 16, "second_order": 0.5, "valid": int(valid.sum()),
            "isolated": int((~valid).sum()), "coverage": float(valid.mean())}
    (REPO / "results/research/issue384/diff_coords_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))

if __name__ == "__main__":
    main()
