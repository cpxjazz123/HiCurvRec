"""Issue #302: the missed-positive pool and the two selection tables (M1 cooc, M2 curvature)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922
K_POS = 4
K_NEG = 4
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_f426afd915a4471f806cdadb04cf52d9/TIGER_2018_brco_rq/result/item_sids.json"
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    multiplicity = Counter(map(tuple, pairs.tolist()))
    observed: dict[int, set] = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    b_sid = json.loads(B_SID.read_text())
    b_l1 = np.array([b_sid[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)

    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()
    neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    quantiles = np.quantile(degree[degree > 0], [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    table = np.load(WEIGHTS)
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    percentile = 2.0 * (table["weight"][order] - 0.75)

    def pair_percentile(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * N_ITEMS + hi
        position = int(np.searchsorted(keys, key))
        if position < len(keys) and keys[position] == key:
            value = float(percentile[position])
            if np.isfinite(value):
                return value
        return float("nan")

    anchors = sorted(observed)
    pos_m1 = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    pos_m2 = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    negatives = np.full((len(anchors), K_NEG), -1, dtype=np.int64)
    covered = fallback = 0
    for row, anchor in enumerate(anchors):
        missed = [t for t in observed[anchor] if int(b_l1[anchor]) != int(b_l1[t])]
        if not missed:
            continue
        pool = [j for j in neigh[anchor] if j not in observed[anchor]]
        if len(pool) < K_NEG:
            continue
        features = []
        for item in missed:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            value = pair_percentile(anchor, item)
            features.append((count, degree_gap, -min(cn, 3), value, item))
        m1_order = sorted(features, key=lambda f: (-f[0], f[1], f[2], f[4]))
        fallback += sum(1 for f in features if not np.isfinite(f[3]))
        m2_order = sorted(features, key=lambda f: (-f[0], -(f[3] if np.isfinite(f[3]) else -1.0), f[1], f[2], f[4]))
        picked_m1 = [f[4] for f in m1_order[:K_POS]]
        picked_m2 = [f[4] for f in m2_order[:K_POS]]
        neg_features = []
        for item in pool:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            neg_features.append((count, degree_gap, -min(cn, 3), item))
        neg_order = sorted(neg_features, key=lambda f: (-f[0], f[1], f[2], f[3]))
        picked_neg = [f[3] for f in neg_order[-K_NEG:]]
        pos_m1[row] = (picked_m1 + [picked_m1[-1]] * K_POS)[:K_POS]
        pos_m2[row] = (picked_m2 + [picked_m2[-1]] * K_POS)[:K_POS]
        negatives[row] = picked_neg
        covered += 1
    anchor_arr = np.array(anchors, dtype=np.int64)
    np.savez_compressed(OUT / "branch_table302.npz", anchors=anchor_arr,
                        pos_m1=pos_m1, pos_m2=pos_m2, negatives=negatives)
    stats = {"schema": "genrec.issue302.tables/1", "anchors": int(len(anchor_arr)),
             "covered": covered, "curvature_fallback_candidates": fallback,
             "k_pos": K_POS, "k_neg": K_NEG,
             "table_sha256": __import__("hashlib").sha256((OUT / "branch_table302.npz").read_bytes()).hexdigest()}
    (OUT / "TABLES_302.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
