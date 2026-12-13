"""Issue #1154: pure-query half-split attribution (read-only statistics).

No Stage3 rerank and no post-processing of retrieval results happen here.  The
caller supplies aligned per-query prediction/target SID rows and a per-query
item triplet.  A query is pure when all three triplet items belong to the same
frozen component arm.  The report is ``ATTRIBUTION_UNDERPOWERED`` when pure
queries are less than 30% of the evaluated queries.
"""
from __future__ import annotations

import numpy as np


def pure_query_mask(triplets, item_arm) -> np.ndarray:
    triplets = np.asarray(triplets, dtype=np.int64)
    item_arm = np.asarray(item_arm, dtype=np.int64)
    if triplets.ndim != 2 or triplets.shape[1] != 3:
        raise ValueError("triplets must be (N, 3)")
    if item_arm.ndim != 1 or triplets.size and triplets.max() >= item_arm.size:
        raise ValueError("item_arm does not cover the triplets")
    arms = item_arm[triplets]
    return (arms[:, 0] >= 0) & (arms[:, 0] == arms[:, 1]) & (arms[:, 1] == arms[:, 2])


def pure_query_report(pred_sids, target_sids, triplets, item_arm, *, min_pure=0.30) -> dict:
    pred = np.asarray(pred_sids, dtype=np.int64)
    target = np.asarray(target_sids, dtype=np.int64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] < 3:
        raise ValueError("pred_sids/target_sids must be aligned (N, >=3) arrays")
    if len(pred) != len(triplets):
        raise ValueError("triplets must align with prediction rows")
    pure = pure_query_mask(triplets, item_arm)
    n = int(len(pure))
    fraction = float(pure.mean()) if n else 0.0
    status = "OK" if fraction >= float(min_pure) else "ATTRIBUTION_UNDERPOWERED"
    out = {
        "schema": "genrec.issue1154.half_split/1",
        "queries": n,
        "pure_queries": int(pure.sum()),
        "pure_fraction": fraction,
        "min_pure": float(min_pure),
        "status": status,
        "arms": {},
    }
    if not pure.any():
        return out
    query_arm = np.asarray(item_arm, dtype=np.int64)[np.asarray(triplets, dtype=np.int64)[pure, 0]]
    for value, name in ((0, "true"), (1, "permuted")):
        mask = query_arm == value
        l1 = pred[pure, 0] == target[pure, 0]
        l2 = l1 & (pred[pure, 1] == target[pure, 1])
        l3 = l2 & (pred[pure, 2] == target[pure, 2])
        out["arms"][name] = {
            "queries": int(mask.sum()),
            "L1": int((l1 & mask).sum()),
            "L2": int((l2 & mask).sum()),
            "L3": int((l3 & mask).sum()),
            "L2|L1": float((l2 & mask).sum() / (l1 & mask).sum()) if (l1 & mask).sum() else None,
            "L3|L2": float((l3 & mask).sum() / (l2 & mask).sum()) if (l2 & mask).sum() else None,
        }
    if "true" in out["arms"] and "permuted" in out["arms"]:
        out["net_L2_hits"] = out["arms"]["true"]["L2"] - out["arms"]["permuted"]["L2"]
        out["net_L3_hits"] = out["arms"]["true"]["L3"] - out["arms"]["permuted"]["L3"]
    return out
