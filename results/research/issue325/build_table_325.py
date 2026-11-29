"""Issue #325: the curvature-ordered sibling negatives (the control = #324 sibS)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
TABLE324 = REPO / "results/research/issue324/branch_table324.npz"
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"
N_ITEMS = 9922
K_NEG = 4


def main() -> int:
    base = np.load(TABLE324)
    anchors = base["anchors"]
    positives = base["pos"]
    control = base["negatives_sibling"]
    b_sid = json.loads(B_SID.read_text())
    l1 = np.array([b_sid[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([b_sid[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    multiplicity = Counter(map(tuple, pairs.tolist()))
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                            shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    degree = np.asarray(und.sum(axis=1)).ravel()
    quantiles = np.quantile(degree[degree > 0], [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)
    neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    observed = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    weights = np.load(WEIGHTS)
    order_w = np.argsort(weights["key"], kind="stable")
    keys_w = weights["key"][order_w]
    percentile = 2.0 * (weights["weight"][order_w] - 0.75)

    def pair_percentile(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * N_ITEMS + hi
        position = int(np.searchsorted(keys_w, key))
        if position < len(keys_w) and keys_w[position] == key:
            value = float(percentile[position])
            if np.isfinite(value):
                return value
        return float("nan")

    negatives_curv = control.copy()
    replaced = 0
    for row, anchor in enumerate(anchors):
        anchor = int(anchor)
        pos = int(positives[row][0]) if positives[row][0] >= 0 else -1
        if pos < 0:
            continue
        pool = [u for u in range(N_ITEMS)
                if l1[u] == l1[pos] and l2[u] != l2[pos]
                and u not in observed.get(anchor, set()) and u != anchor]
        if len(pool) < K_NEG:
            continue
        def sort_key(u):
            value = pair_percentile(anchor, u)
            value = -1e18 if not np.isfinite(value) else value
            return (-value, -(multiplicity.get((anchor, u), 0) + multiplicity.get((u, anchor), 0)),
                    abs(int(deg_bucket[anchor]) - int(deg_bucket[u])),
                    -min(len(neigh[anchor] & neigh[u]), 3), u)
        ranked = sorted(pool, key=sort_key)
        chosen = ranked[:K_NEG]
        negatives_curv[row] = chosen
        if any(int(negatives_curv[row][k]) != int(control[row][k]) for k in range(K_NEG)):
            replaced += 1
    np.savez_compressed(OUT / "branch_table325.npz", anchors=anchors, pos=positives,
                        negatives_control=control, negatives_curv=negatives_curv)
    summary = {"schema": "genrec.issue325.table/1", "anchors": int(len(anchors)),
               "k_neg": K_NEG, "rows_replaced_vs_sibS": replaced,
               "table_sha256": __import__("hashlib").sha256(
                   (OUT / "branch_table325.npz").read_bytes()).hexdigest(),
               "reference_sid_sha256": __import__("hashlib").sha256(B_SID.read_bytes()).hexdigest()}
    (OUT / "TABLE_325.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
