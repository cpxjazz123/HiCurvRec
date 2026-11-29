"""Issue #326: history-conditioned ordering of the sibling-L2 negatives."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
TABLE324 = REPO / "results/research/issue324/branch_table324.npz"
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
N_ITEMS = 9922
K_NEG = 4
ALPHA = 1.0
RECENCY = 0.8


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
    histories: dict[int, list[list[int]]] = defaultdict(list)
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
        histories[int(history[-1])].append([int(x) for x in history])
    pairs = np.asarray(pairs, dtype=np.int64)
    multiplicity = Counter(map(tuple, pairs.tolist()))
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                            shape=(N_ITEMS, N_ITEMS)).tocsr()
    forward.data[:] = 1.0
    degree = np.asarray(forward.sum(axis=1)).ravel()
    observed = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    negatives_hist = control.copy()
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
        hist_list = histories.get(anchor, [])
        history = hist_list[0] if hist_list else [anchor]
        weights = np.array([RECENCY ** position for position in range(len(history) - 1, -1, -1)])
        weights = weights / weights.sum()

        def score(u: int) -> float:
            total = 0.0
            for weight, h in zip(weights, history):
                if h == u:
                    continue
                count = float(forward[h, u])
                denom = float(degree[h]) + ALPHA * N_ITEMS
                total += weight * ((count + ALPHA) / denom)
            return total

        ranked = sorted(pool, key=lambda u: (-score(u),
                                             -(multiplicity.get((anchor, u), 0)
                                               + multiplicity.get((u, anchor), 0)), u))
        chosen = ranked[:K_NEG]
        negatives_hist[row] = chosen
        if any(int(negatives_hist[row][k]) != int(control[row][k]) for k in range(K_NEG)):
            replaced += 1
    np.savez_compressed(OUT / "branch_table326.npz", anchors=anchors, pos=positives,
                        negatives_control=control, negatives_history=negatives_hist)
    summary = {"schema": "genrec.issue326.table/1", "anchors": int(len(anchors)),
               "k_neg": K_NEG, "recency": RECENCY, "alpha": ALPHA,
               "rows_replaced_vs_sibS": replaced,
               "table_sha256": __import__("hashlib").sha256(
                   (OUT / "branch_table326.npz").read_bytes()).hexdigest(),
               "reference_sid_sha256": __import__("hashlib").sha256(B_SID.read_bytes()).hexdigest()}
    (OUT / "TABLE_326.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
