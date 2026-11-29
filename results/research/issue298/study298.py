"""Issue #298 §3: the in-training time hold-out direction study for the topology branch.

Per user, the training rows split 50/50 (early graph / late labels). For each early anchor and each
of its graph neighbours not in the observed pair, the role is triangle (a common triangle with the
anchor), wedge (degree >= 2, no triangle) or chain (degree 1). The late label: the pair appears as a
later transition of the anchor. The role rule predicts triangle pairs persist more than chain
pairs. The gate (pre-registered): the AUC (triangle = positive vs chain = negative) >= 0.55 with the
bootstrap 95 % CI lower bound > 0.50, and the curvature percentile within the ambiguous wedge class
adds the same directional test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922
SEED = 42
BOOTSTRAP = 2000
MIN_AUC = 0.55
MIN_CI = 0.50
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    p = np.asarray(pos, dtype=float)
    n = np.asarray(neg, dtype=float)
    allv = np.concatenate([p, n])
    ranks = pd.Series(allv).rank().to_numpy()
    return float((ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n)))


def boot_ci(pos, neg, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    values = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    out = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(values), size=len(values))
        a = auc(values[idx][labels[idx] == 1], values[idx][labels[idx] == 0])
        if a is not None:
            out.append(a)
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))] if out else None


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["user", "seen_history", "target"])
    rows = []
    for user, history, target in zip(frame["user"].to_numpy(), frame["seen_history"].to_numpy(),
                                     frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        rows.append((int(user), int(history[-1]), int(target),
                     tuple(int(x) for x in history) + (int(target),)))
    early, late = [], []
    start = 0
    for end in range(1, len(rows) + 1):
        if end == len(rows) or rows[end][0] != rows[start][0]:
            block = rows[start:end]
            cut = max(1, len(block) // 2) if len(block) > 1 else len(block)
            early.extend(block[:cut])
            late.extend(block[cut:])
            start = end
    late_set = {(a, t) for _, a, t, _ in late}

    early_pairs = np.array([(a, t) for _, a, t, _ in early], dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(early_pairs)), (early_pairs[:, 0], early_pairs[:, 1])),
                            shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()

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

    neigh_sets = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    roles = {"triangle": [], "wedge": [], "chain": []}
    wedge_curv = []
    seen_edges = set()
    for _, anchor, target, excluded in early:
        excluded_set = set(excluded)
        for item in neigh_sets[anchor]:
            item = int(item)
            if item in excluded_set:
                continue
            edge = (anchor, item)
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            common = len(neigh_sets[anchor] & neigh_sets[item])
            if common > 0:
                roles["triangle"].append((anchor, item, (anchor, item) in late_set))
            elif degree[item] >= 2:
                roles["wedge"].append((anchor, item, (anchor, item) in late_set))
            else:
                roles["chain"].append((anchor, item, (anchor, item) in late_set))
    result = {}
    for role, entries in roles.items():
        persisted = sum(1 for *_, hit in entries if hit)
        result[role] = {"pairs": len(entries), "persisted": persisted,
                        "persistence_rate": persisted / len(entries) if entries else None}
    tri_rate = [1.0 if hit else 0.0 for *_, hit in roles["triangle"]]
    chain_rate = [1.0 if hit else 0.0 for *_, hit in roles["chain"]]
    auc_roles = auc(tri_rate, chain_rate)
    ci_roles = boot_ci(tri_rate, chain_rate)
    for anchor, item, hit in roles["wedge"]:
        value = pair_percentile(anchor, item)
        if np.isfinite(value):
            wedge_curv.append((value, 1.0 if hit else 0.0))
    wedge_pos = [v for v, hit in wedge_curv if hit]
    wedge_neg = [v for v, hit in wedge_curv if not hit]
    auc_wedge = auc(wedge_pos, wedge_neg)
    ci_wedge = boot_ci(wedge_pos, wedge_neg) if wedge_pos and wedge_neg else None
    report = {
        "schema": "genrec.issue298.study/1",
        "windows": {"early_rows": len(early), "late_rows": len(late)},
        "roles": result,
        "role_direction": {"auc_triangle_vs_chain": auc_roles, "ci95": ci_roles,
                           "gate": {"min_auc": MIN_AUC, "min_ci": MIN_CI}},
        "wedge_curvature": {"pairs": len(wedge_curv), "positives": len(wedge_pos),
                            "negatives": len(wedge_neg), "auc_high": auc_wedge, "ci95": ci_wedge},
    }
    report["role_direction"]["passed"] = bool(
        auc_roles is not None and auc_roles >= MIN_AUC and ci_roles and ci_roles[0] > MIN_CI)
    (OUT / "STUDY_298.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1)[:1600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
