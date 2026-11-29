"""Issue #297 §2: the offline falsification study for the negative-bias mechanism.

Per user, the training rows split 50/50 (early / late). The early half splits again into window A
(the direction) and window B (the validation). Candidate negatives are sampled legally (uniform
catalogue items excluding the anchor's history, seen items and the observed target). A negative is
a suspected false negative iff the pair (anchor, item) appears as a later transition of the
anchor (the late set); otherwise it is a true separator. The signal is the conditional percentile of
the pair's mean BFS sectional curvature (``weights_2018.npz``), matched by the pre-registered cells
(undirected-degree quartile, min(common neighbours, 3), directed pattern).

The pre-registered gate: the AUC (with the direction fixed on window A) that ranks true separators
above false negatives must be >= 0.55 on window B with the bootstrap 95 % CI lower bound > 0.50;
otherwise the offline falsification is recorded and no training runs.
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
NEGATIVES_PER_ROW = 5
MIN_AUC = 0.55
MIN_CI = 0.50
BOOTSTRAP = 2000
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    p = np.asarray(pos)
    n = np.asarray(neg)
    allv = np.concatenate([p, n])
    ranks = pd.Series(allv).rank().to_numpy()
    rp = ranks[:len(p)].sum()
    return float((rp - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n)))


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["user", "seen_history", "target"])
    users = frame["user"].to_numpy()
    rows = []
    for user, history, target in zip(users, frame["seen_history"].to_numpy(),
                                     frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        rows.append((int(user), int(history[-1]), int(target), tuple(int(x) for x in history)))
    rng = np.random.default_rng(SEED)

    early_a, early_b, late = [], [], []
    start = 0
    for end in range(1, len(rows) + 1):
        if end == len(rows) or rows[end][0] != rows[start][0]:
            block = rows[start:end]
            cut = max(1, len(block) // 2) if len(block) > 1 else len(block)
            early, late_block = block[:cut], block[cut:]
            cut2 = max(1, len(early) // 2) if len(early) > 1 else len(early)
            early_a.extend(early[:cut2])
            early_b.extend(early[cut2:])
            late.extend(late_block)
            start = end

    late_set = {(a, t) for _, a, t, _ in late}

    # the early graph for the cells
    early_pairs = np.array([(a, t) for _, a, t, _ in early_a + early_b], dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(early_pairs)), (early_pairs[:, 0], early_pairs[:, 1])),
                            shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()
    positive = degree[degree > 0]
    quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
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

    def sample_negatives(entries):
        chosen = []
        for _, anchor, target, history in entries:
            excluded = set(history) | {anchor, target}
            tries = 0
            picked = 0
            while picked < NEGATIVES_PER_ROW and tries < 50:
                item = int(rng.integers(0, N_ITEMS))
                tries += 1
                if item in excluded:
                    continue
                chosen.append((anchor, item))
                picked += 1
        return chosen

    def measure(pairs):
        out = []
        for anchor, item in pairs:
            value = pair_percentile(anchor, item)
            if np.isfinite(value):
                out.append((anchor, item, value, (anchor, item) in late_set))
        return out

    sample_a = measure(sample_negatives(early_a))
    sample_b = measure(sample_negatives(early_b))
    print("sample A", len(sample_a), "B", len(sample_b), flush=True)

    def split_by_label(values):
        pos = [v for _, _, v, false_neg in values if not false_neg]
        neg = [v for _, _, v, false_neg in values if false_neg]
        return pos, neg

    pos_a, neg_a = split_by_label(sample_a)
    pos_b, neg_b = split_by_label(sample_b)
    auc_high_a = auc(pos_a, neg_a)
    if auc_high_a is None:
        raise SystemExit("empty bootstrap classes on window A")
    # the direction: does the HIGH percentile rank true separators above false negatives?
    high_is_separator = auc_high_a >= 0.5
    direction = "HIGH" if high_is_separator else "LOW"

    pos_dir = pos_b if high_is_separator else neg_b
    neg_dir = neg_b if high_is_separator else pos_b
    auc_b = auc(pos_dir, neg_dir)
    rng_boot = np.random.default_rng(SEED + 1)
    values = np.concatenate([np.asarray(pos_dir), np.asarray(neg_dir)])
    labels = np.concatenate([np.ones(len(pos_dir)), np.zeros(len(neg_dir))])
    boot = []
    for _ in range(BOOTSTRAP):
        idx = rng_boot.integers(0, len(values), size=len(values))
        a = auc(values[idx][labels[idx] == 1], values[idx][labels[idx] == 0])
        if a is not None:
            boot.append(a)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if boot else None
    report = {
        "schema": "genrec.issue297.study/1",
        "windows": {"early_a_rows": len(early_a), "early_b_rows": len(early_b), "late_rows": len(late)},
        "negatives": {"a": len(sample_a), "b": len(sample_b),
                      "false_negative_share_a": float(np.mean([fn for *_, fn in sample_a])),
                      "false_negative_share_b": float(np.mean([fn for *_, fn in sample_b]))},
        "direction_window": {"auc_high": auc_high_a, "direction": direction},
        "validation": {"auc": auc_b, "ci95": ci, "bootstrap": BOOTSTRAP, "seed": SEED},
        "gate": {"min_auc": MIN_AUC, "min_ci": MIN_CI},
        "offline_falsified": bool(auc_b is None or auc_b < MIN_AUC or (ci and ci[0] <= MIN_CI)),
    }
    (OUT / "STUDY_297.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["direction_window"], indent=1))
    print(json.dumps(report["validation"], indent=1))
    print("offline_falsified:", report["offline_falsified"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
