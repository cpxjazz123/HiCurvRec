"""Issue #347: freeze the original weighted item graph + the triangle-supernode incidence."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
N = 9922
TOP_TRIANGLES = 4096
EDGE_CAP = 64
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    frame = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["history", "target"]).to_pylist()
    counts = Counter()
    for r in frame:
        h = [int(x) for x in (r["history"] or [])]
        seq = list(zip(h[:-1], h[1:])) + ([(h[-1], int(r["target"]))] if h else [])
        for a, b in seq:
            if a != b:
                counts[(a, b)] += 1
    # the edge cap: the per-node out-neighbours by the weight
    out = {}
    for (a, b), c in counts.items():
        out.setdefault(a, []).append((c, b))
    rows, cols, vals = [], [], []
    for a, lst in out.items():
        lst.sort(key=lambda t: (-t[0], t[1]))
        for c, b in lst[:EDGE_CAP]:
            rows.append(a); cols.append(b); vals.append(c)
    adj = sp.coo_matrix((np.log1p(vals), (rows, cols)), shape=(N, N)).tocsr()
    # the closed directed triangles (a->b->c->a) with the canonical rotation
    a = adj.copy(); a.data[:] = 1.0
    tri = (a @ a).tocsr()            # the two-hop
    tri = tri.multiply(a.T)          # the two-hop landing on the reverse of a->a
    tri = ((tri > 0).astype(np.float32)).tocsr()
    coo = tri.tocoo()
    seen = set()
    tris = []
    for x, y in zip(coo.row, coo.col):
        i, j, k = int(x), int(y), None
        # the two-hop i->?->y with the reverse y->i: the middle = the j
        for mid in adj.indices[adj.indptr[i]:adj.indptr[i + 1]]:
            if adj[int(mid), int(y)] > 0:
                k = int(mid)
                break
        if k is None:
            continue
        rot = min((i, k, int(y)), (k, int(y), i), (int(y), i, k))
        if rot in seen:
            continue
        seen.add(rot)
        support = min(counts.get((rot[0], rot[1]), 0), counts.get((rot[1], rot[2]), 0),
                      counts.get((rot[2], rot[0]), 0))
        tris.append((support, rot))
    tris.sort(key=lambda t: (-t[0], t[1]))
    tris = tris[:TOP_TRIANGLES]
    # the incidence: item <-> supernode (the 3 members)
    h_rows, h_cols = [], []
    for s, (_sup, members) in enumerate(tris):
        for m in members:
            h_rows.append(m); h_cols.append(s)
    incidence = sp.coo_matrix((np.ones(len(h_rows), dtype=np.float32), (h_rows, h_cols)),
                              shape=(N, len(tris))).tocsr()
    stats = {"schema": "genrec.issue347.graph/1",
             "edges_kept": int(adj.nnz), "triangles_kept": len(tris),
             "triangle_support_max": int(tris[0][0]) if tris else 0,
             "triangle_support_min": int(tris[-1][0]) if tris else 0,
             "edge_cap": EDGE_CAP, "top_triangles": TOP_TRIANGLES,
             "train_input_sha256": sha(REPO / "results/stage0_build_parquet_2018/train.parquet")}
    np.savez_compressed(OUT / "graph_347.npz",
                        adj_indptr=adj.indptr.astype(np.int64), adj_indices=adj.indices.astype(np.int64),
                        adj_data=adj.data.astype(np.float32),
                        inc_indptr=incidence.indptr.astype(np.int64),
                        inc_indices=incidence.indices.astype(np.int64),
                        triangles=np.array([t[1] for t in tris], dtype=np.int64))
    (OUT / "GRAPH_347.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
