"""Issue #353: the mixed (80% direct successors + 20% Jaccard structural) soft-label table."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922
DIRECT_SHARE = 0.8
STRUCT_SHARE = 0.2
SEED = 42
EARLY_FRACTION = 0.8
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402


def main() -> int:
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    direct = defaultdict(set)
    early_pairs = []
    late_pairs = []
    cut = int(len(train) * EARLY_FRACTION)
    for i, r in enumerate(train):
        h, t = r["seen_history"], r["target"]
        if not h or t is None:
            continue
        a, t = int(h[-1]), int(t)
        direct[a].add(t)
        (early_pairs if i < cut else late_pairs).append((a, t))
    graph = load_graph()
    und = graph.undirected.tocsr()
    n = und.shape[0]
    nbr = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(n)]
    rows, cols, vals = [], [], []
    n_direct = np.zeros(n, dtype=np.int64)
    n_struct = np.zeros(n, dtype=np.int64)
    mode = np.zeros(n, dtype=np.int8)  # 0 skip, 1 direct only, 2 struct only, 3 both
    for a in range(n):
        d = direct.get(a, set())
        st = Counter()
        cand = set()
        for w in nbr[a]:
            cand |= nbr[w]
        cand -= nbr[a]
        cand.discard(a)
        for b in cand:
            inter = len(nbr[a] & nbr[b])
            union = len(nbr[a] | nbr[b])
            if inter > 0 and union > 0:
                st[b] = inter / union
        n_direct[a] = len(d)
        n_struct[a] = len(st)
        if not d and not st:
            mode[a] = 0
            continue
        if d and st:
            mode[a] = 3
            dw = {b: DIRECT_SHARE / len(d) for b in d}
            tot = sum(st.values())
            sw = {b: STRUCT_SHARE * v / tot for b, v in st.items()}
            merged = Counter(dw)
            merged.update(sw)
        elif d:
            mode[a] = 1
            merged = Counter({b: 1.0 / len(d) for b in d})
        else:
            mode[a] = 2
            tot = sum(st.values())
            merged = Counter({b: v / tot for b, v in st.items()})
        for b, w in merged.items():
            rows.append(a); cols.append(b); vals.append(w)
    order = np.argsort(np.array(rows, dtype=np.int64), kind="stable")
    rows_a = np.array(rows, dtype=np.int64)[order]
    cols_a = np.array(cols, dtype=np.int64)[order]
    vals_a = np.array(vals, dtype=np.float32)[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, rows_a + 1, 1)
    indptr = np.cumsum(indptr)
    np.savez_compressed(
        OUT / "targets_353.npz",
        indptr=indptr, indices=cols_a.astype(np.int32), data=vals_a,
        n_direct=n_direct, n_struct=n_struct, mode=mode,
        early_anchor=np.array([p[0] for p in early_pairs], dtype=np.int32),
        early_target=np.array([p[1] for p in early_pairs], dtype=np.int32),
        late_anchor=np.array([p[0] for p in late_pairs], dtype=np.int32),
        late_target=np.array([p[1] for p in late_pairs], dtype=np.int32),
        direct_share=np.float64(DIRECT_SHARE))
    summary = {"schema": "genrec.issue353.targets/1", "items": n,
               "anchors_with_targets": int((mode > 0).sum()),
               "mode_counts": {"skip": int((mode == 0).sum()), "direct_only": int((mode == 1).sum()),
                                "struct_only": int((mode == 2).sum()), "both": int((mode == 3).sum())},
               "pairs": int(len(vals_a)),
               "row_sum_check": {"min": float(np.add.reduceat(vals_a, indptr[:-1]).min()),
                                  "max": float(np.add.reduceat(vals_a, indptr[:-1]).max())},
               "early_pairs": len(early_pairs), "late_pairs": len(late_pairs),
               "direct_share": DIRECT_SHARE,
               "graph_sha256": __import__("hashlib").sha256(
                   (REPO / "assets/behavior_graph_2018/undirected.npz").read_bytes()).hexdigest()}
    (OUT / "TARGETS_353.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
