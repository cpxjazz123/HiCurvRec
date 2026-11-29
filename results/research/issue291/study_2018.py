"""Issue #291 (2018 data): the in-training held-out direction study.

Per user, the first half of the 2018 training pairs builds the graph; the second half supplies the
label. Strong = an early pair that persists into the late half; weak = an early pair that does not.
Both are matched by the cell (undirected-degree quartile, min(common neighbours, 3), directed
pattern). The curvature of a pair is ``sqrt(kappa_s * kappa_c)`` from the 2018 per-item table
(``results/research/issue167/kappa_2018.json``) — the same definition the candidate's weights use.
Writes STUDY_2018.json with the AUC, the bootstrap CI and the coverage.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "STUDY_2018.json"
N_ITEMS = 9922
SEED = 42
CAP = 2500


def main() -> dict:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["user", "seen_history", "target"])
    users = frame["user"].to_numpy()
    assert np.all(users[:-1] <= users[1:])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    kappa_map = json.load(open(REPO / "results/research/issue167/kappa_2018.json"))["kappa"]
    kappa = np.full(N_ITEMS, np.nan)
    for key, value in kappa_map.items():
        index = int(key)
        if 0 <= index < N_ITEMS and isinstance(value, (int, float)) and value > 0:
            kappa[index] = float(value)

    def pair_kappa(s: np.ndarray, c: np.ndarray) -> np.ndarray:
        value = np.sqrt(kappa[s] * kappa[c])
        return value

    # per-user temporal split at 50 %
    early, late = [], []
    keep = np.array([h is not None and len(h) > 0 and t is not None
                     for h, t in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy())])
    user_of = users[keep]
    start = 0
    for end in range(1, len(user_of) + 1):
        if end == len(user_of) or user_of[end] != user_of[start]:
            block = pairs[start:end]
            cut = max(1, len(block) // 2) if len(block) > 1 else len(block)
            early.append(block[:cut])
            late.append(block[cut:])
            start = end
    early = np.concatenate(early)
    late = np.concatenate(late)

    D = sp.csr_matrix((np.ones(len(early)), (early[:, 0], early[:, 1])), shape=(N_ITEMS, N_ITEMS))
    U = sp.csr_matrix((np.ones(2 * len(early)),
                       (np.concatenate([early[:, 0], early[:, 1]]),
                        np.concatenate([early[:, 1], early[:, 0]]))), shape=(N_ITEMS, N_ITEMS))
    U.data[:] = 1.0
    D.data[:] = 1.0
    degree = np.asarray(U.sum(axis=1)).ravel()
    positive = degree[degree > 0]
    quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    late_set = set(map(tuple, late.tolist()))
    early_pairs = np.unique(early, axis=0)
    strong, weak = [], []
    for s, c in early_pairs:
        s, c = int(s), int(c)
        cn = int(U.getrow(s).multiply(U.getrow(c)).nnz)
        if cn < 1:
            continue
        dpat = (int(D[s, c] > 0), int(D[c, s] > 0))
        entry = (s, c, int(deg_bucket[s]), min(cn, 3), dpat)
        (strong if (s, c) in late_set else weak).append(entry)

    cells = {}
    for s, c, dq, cn, dp in weak:
        cells.setdefault((dq, cn, dp), []).append((s, c))
    rng.shuffle(strong)
    picked_s, picked_w = [], []
    for s, c, dq, cn, dp in strong:
        pool = cells.get((dq, cn, dp))
        if not pool:
            continue
        w = pool[rng.integers(0, len(pool))]
        picked_s.append((s, c, (dq, cn, dp)))
        picked_w.append((w[0], w[1], (dq, cn, dp)))
        if len(picked_s) >= CAP:
            break

    def measure(entries):
        s = np.array([e[0] for e in entries])
        c = np.array([e[1] for e in entries])
        values = pair_kappa(s, c)
        return values

    cs, cw = measure(picked_s), measure(picked_w)
    keep_s = ~np.isnan(cs)
    keep_w = ~np.isnan(cw)
    S = [p for p, k in zip(picked_s, keep_s) if k]
    cs = cs[keep_s]
    W = [p for p, k in zip(picked_w, keep_w) if k]
    cw = cw[keep_w]

    def auc(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return None
        p = np.asarray(pos)
        n = np.asarray(neg)
        allv = np.concatenate([p, n])
        ranks = pd.Series(allv).rank().to_numpy()
        rp = ranks[:len(p)].sum()
        return float((rp - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n)))

    overall = auc(cs, cw)
    boot = []
    rng2 = np.random.default_rng(SEED + 1)
    values = np.concatenate([cs, cw])
    labels = np.concatenate([np.ones(len(cs)), np.zeros(len(cw))])
    for _ in range(2000):
        idx = rng2.integers(0, len(values), size=len(values))
        b = auc(values[idx][labels[idx] == 1], values[idx][labels[idx] == 0])
        if b is not None:
            boot.append(b)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else None
    cells_rows = {}
    for (s, c, key), v in list(zip(picked_s, cs)):
        cells_rows.setdefault(str(key), {"pos": [], "neg": []})["pos"].append(float(v))
    for (s, c, key), v in list(zip(picked_w, cw)):
        cells_rows.setdefault(str(key), {"pos": [], "neg": []})["neg"].append(float(v))
    report = {
        "schema": "genrec.issue291.study2018/1",
        "early_pairs": int(len(early)), "late_pairs": int(len(late)),
        "strong_candidates": int(len(strong)), "weak_candidates": int(len(weak)),
        "matched_pairs": int(len(picked_s)), "curvature_coverage": {"strong": int(keep_s.sum()),
                                                                    "weak": int(keep_w.sum())},
        "auc": overall, "auc_ci95": ci, "bootstrap": 2000, "seed": SEED,
        "cells_used": len({k for _, _, k in picked_s}),
        "kappa_items_defined": int(np.isfinite(kappa).sum()),
        "direction": "HIGHER" if (overall or 0) >= 0.5 else "LOWER",
        "per_cell_auc": {k: auc(v["pos"], v["neg"]) for k, v in cells_rows.items()},
    }
    (OUT).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("auc", "auc_ci95", "direction", "curvature_coverage",
                                              "matched_pairs", "cells_used")}, indent=1))
    return report


if __name__ == "__main__":
    main()
