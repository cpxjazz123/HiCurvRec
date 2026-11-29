"""Issue #301: the C/D/E branch tables (single-variable departures from the #300 B table)."""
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
DONOR_BUDGET = 2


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
    last_position = {}
    for index, (a, t) in enumerate(pairs.tolist()):
        last_position[(a, t)] = index
    observed: dict[int, set] = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()
    neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    quantiles = np.quantile(degree[degree > 0], [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)
    native = json.loads((REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json").read_text())
    native_l1 = np.array([native[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)

    anchors = sorted(observed)
    index = {anchor: row for row, anchor in enumerate(anchors)}
    base = np.load(REPO / "results/research/issue300/branch_table.npz")
    base_order = np.argsort(base["anchors"], kind="stable")
    base_anchors = base["anchors"][base_order]
    base_pos = base["pos_cooc"][base_order]
    base_neg = base["negatives"][base_order]
    base_covered = base_pos[:, 0] >= 0

    n = len(anchors)
    pos_cooc = np.full((n, K_POS), -1, dtype=np.int64)
    pos_recency = np.full((n, K_POS), -1, dtype=np.int64)
    pos_cover = np.full((n, K_POS), -1, dtype=np.int64)
    negatives = np.full((n, K_NEG), -1, dtype=np.int64)
    negatives_hard = np.full((n, K_NEG), -1, dtype=np.int64)
    donors = entered = 0

    def features_for(anchor):
        pool = [j for j in neigh[anchor] if j not in observed[anchor]]
        feats = []
        for item in pool:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            triangle = 1 if cn > 0 else 0
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            recent = max(last_position.get((anchor, item), -1), last_position.get((item, anchor), -1))
            feats.append((count, triangle, degree_gap, -min(cn, 3), recent, item))
        return feats

    for row_base, anchor in enumerate(base_anchors.tolist()):
        if not base_covered[row_base]:
            continue
        row = index[int(anchor)]
        feats = features_for(int(anchor))
        chosen = set(int(x) for x in base_pos[row_base])
        recency_order = sorted(feats, key=lambda f: (-f[0], -f[4], f[2], f[3], f[5]))
        picked_recency = [f[5] for f in recency_order[:K_POS]]
        hard_pool = [f for f in feats if f[5] not in chosen]
        hard_order = sorted(hard_pool, key=lambda f: (0 if native_l1[anchor] == native_l1[f[5]] else 1,
                                                      -f[0], f[2], f[3], f[5]))
        picked_hard = [f[5] for f in hard_order[:K_NEG]]
        if len(picked_hard) < K_NEG:
            picked_hard = [f[5] for f in hard_order] + [hard_order[-1][5]] * (K_NEG - len(hard_order))
        positive_pool = [f[5] for f in sorted(feats, key=lambda f: (-f[0], f[2], f[3], f[5]))]
        if len(positive_pool) >= K_POS + K_NEG:
            picked_cover = (list(base_pos[row_base][:DONOR_BUDGET]) * 2)[:K_POS]
            donors += 1
        else:
            picked_cover = list(base_pos[row_base])
        pos_cooc[row] = base_pos[row_base]
        negatives[row] = base_neg[row_base]
        pos_recency[row] = picked_recency
        negatives_hard[row] = picked_hard
        pos_cover[row] = picked_cover

    # the coverage arm admits the legal low-coverage anchors beyond B, with the freed budget
    # conserved: donors give 2 each, and the entrants receive 2 (the first ones) or 1, so the
    # distinct-positive total equals B's.
    covered_set = {int(a) for a in base_anchors[base_covered]}
    entering = []
    for anchor in anchors:
        if anchor in covered_set:
            continue
        feats = features_for(anchor)
        if not feats:
            continue
        ordered = [f[5] for f in sorted(feats, key=lambda f: (-f[0], f[2], f[3], f[5]))]
        entering.append((anchor, ordered))
    entering.sort(key=lambda pair: -len(pair[1]))
    freed = (K_POS - DONOR_BUDGET) * len(covered_set)
    for position, (anchor, pool) in enumerate(entering):
        k = 2 if position < max(0, freed - (len(entering) - 1)) and len(pool) >= 2 else 1
        k = min(k, len(pool))
        chosen = pool[:k]
        row = index[int(anchor)]
        pos_cover[row] = (chosen + [chosen[-1]] * K_POS)[:K_POS]
        negatives[row] = (pool[-K_NEG:] * K_NEG)[:K_NEG]
        entered += 1

    anchor_arr = np.array(anchors, dtype=np.int64)
    np.savez_compressed(OUT / "branch_table301.npz", anchors=anchor_arr,
                        pos_cooc=pos_cooc, pos_recency=pos_recency, pos_cover=pos_cover,
                        negatives=negatives, negatives_hard=negatives_hard)
    covered = int(base_covered.sum())
    stats = {"schema": "genrec.issue301.tables/1", "anchors": int(len(anchor_arr)),
             "covered": int(covered), "donors": donors, "newly_entered": entered,
             "k_pos": K_POS, "k_neg": K_NEG,
             "table_sha256": __import__("hashlib").sha256((OUT / "branch_table301.npz").read_bytes()).hexdigest()}
    (OUT / "TABLES_301.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
