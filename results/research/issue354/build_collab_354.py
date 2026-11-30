"""Issue #354 group 1: the training-side collaborative item representation (PPMI + SVD of the frozen graph)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DIM = 64
SEED = 42
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402


def main() -> int:
    und = load_graph().undirected.tocsr().astype(np.float64)
    n = und.shape[0]
    total = und.sum()
    row = np.asarray(und.sum(1)).ravel()
    coo = und.tocoo()
    pmi = np.log((coo.data * total) / (row[coo.row] * row[coo.col]) + 1e-12)
    ppmi = np.zeros_like(coo.data)
    mask = pmi > 0
    ppmi[mask] = pmi[mask]
    mat = und.copy()
    mat.data = ppmi
    mat.eliminate_zeros()
    from scipy.sparse.linalg import svds
    rng = np.random.default_rng(SEED)
    v0 = rng.standard_normal(min(mat.shape))
    u, s, vt = svds(mat, k=DIM, v0=v0)
    z = u * np.sqrt(s)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    np.savez_compressed(OUT / "collab_354.npz", z=z.astype(np.float32), dim=DIM,
                        graph_sha256=__import__("hashlib").sha256(
                            (REPO / "assets/behavior_graph_2018/undirected.npz").read_bytes()).hexdigest())
    summary = {"schema": "genrec.issue354.collab/1", "items": int(n), "dim": DIM,
               "singular_max": float(s.max()), "singular_min": float(s.min()),
               "z_norm_mean": float(np.linalg.norm(z, axis=1).mean())}
    (OUT / "COLLAB_354.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
