"""Issue #324: the sibling-L2 vs control negative tables (shared positives/anchors)."""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
BASE_TABLE = REPO / "results/research/issue304/branch_table304.npz"
N_ITEMS = 9922
K_NEG = 4


def main() -> int:
    base = np.load(BASE_TABLE)
    anchors = base["anchors"]
    positives = base["pos_cooc"]
    negatives_control = base["negatives"]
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
    sibling = negatives_control.copy()
    fallback = 0
    replaced = 0
    for row, anchor in enumerate(anchors):
        anchor = int(anchor)
        pos = int(positives[row][0]) if positives[row][0] >= 0 else -1
        if pos < 0:
            continue
        pool = [u for u in range(N_ITEMS)
                if l1[u] == l1[pos] and l2[u] != l2[pos]
                and u not in observed.get(anchor, set()) and u != anchor]
        if not pool:
            fallback += 1
            continue
        ranked = sorted(pool, key=lambda u: (-(multiplicity.get((anchor, u), 0)
                                              + multiplicity.get((u, anchor), 0)),
                                             abs(int(deg_bucket[anchor]) - int(deg_bucket[u])),
                                             -min(len(neigh[anchor] & neigh[u]), 3), u))
        chosen = ranked[:K_NEG]
        while len(chosen) < K_NEG:
            chosen.append(chosen[-1])
        sibling[row] = chosen
        if any(int(sibling[row][k]) != int(negatives_control[row][k]) for k in range(K_NEG)):
            replaced += 1
    np.savez_compressed(OUT / "branch_table324.npz", anchors=anchors,
                        pos=positives, negatives_control=negatives_control,
                        negatives_sibling=sibling)
    summary = {"schema": "genrec.issue324.tables/1", "anchors": int(len(anchors)),
               "k_neg": K_NEG, "rows_replaced": replaced, "rows_fallback": fallback,
               "table_sha256": __import__("hashlib").sha256(
                   (OUT / "branch_table324.npz").read_bytes()).hexdigest(),
               "reference_sid_sha256": __import__("hashlib").sha256(B_SID.read_bytes()).hexdigest()}
    (OUT / "TABLES_324.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
