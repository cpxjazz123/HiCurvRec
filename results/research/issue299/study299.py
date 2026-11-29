"""Issue #299 stage 1: paired per-anchor Precision@K — co-occurrence vs triangle-preferred selection.

Per unique early anchor, the candidate pool = the early-graph neighbours (excluding the anchor's
observed targets and itself). Both groups use the same pool and K=4, and differ only inside the
co-occurrence level: the co-occurrence group orders by (count desc, degree closeness, CN closeness);
the topology group orders by (count desc, triangle flag desc, degree closeness, CN closeness). The
per-anchor precision = the share of the selected pairs that reappear in the anchor's late
transitions. The gate: the paired mean difference with the bootstrap 95 % CI lower bound > 0 and
coverage >= 30 %.
"""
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
SEED = 42
K = 4
BOOTSTRAP = 2000
MIN_COVERAGE = 0.30


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["user", "seen_history", "target"])
    rows = []
    for user, history, target in zip(frame["user"].to_numpy(), frame["seen_history"].to_numpy(),
                                     frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        rows.append((int(user), int(history[-1]), int(target)))
    early, late = [], []
    start = 0
    for end in range(1, len(rows) + 1):
        if end == len(rows) or rows[end][0] != rows[start][0]:
            block = rows[start:end]
            cut = max(1, len(block) // 2) if len(block) > 1 else len(block)
            early.extend(block[:cut])
            late.extend(block[cut:])
            start = end
    late_set = {(a, t) for _, a, t in late}
    multiplicity = Counter((a, t) for _, a, t in early)
    observed = {}
    for _, a, t in early:
        observed.setdefault(a, set()).add(t)

    early_pairs = np.array([(a, t) for _, a, t in early], dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(early_pairs)), (early_pairs[:, 0], early_pairs[:, 1])),
                            shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()
    neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    positive = degree[degree > 0]
    quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    anchors = sorted(observed)
    rng = np.random.default_rng(SEED)
    diffs = []
    per_anchor = []
    covered = 0
    for anchor in anchors:
        pool = [j for j in neigh[anchor] if j not in observed[anchor]]
        if not pool:
            continue
        features = []
        for item in pool:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            triangle = 1 if cn > 0 else 0
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            features.append((count, triangle, degree_gap, -min(cn, 3), item))
        cooc_order = sorted(features, key=lambda f: (-f[0], f[2], f[3], f[4]))
        topo_order = sorted(features, key=lambda f: (-f[0], -f[1], f[2], f[3], f[4]))
        picked_cooc = cooc_order[:K]
        picked_topo = topo_order[:K]
        if sum(f[1] for f in features) == 0:
            continue
        covered += 1
        precision_cooc = np.mean([1.0 if (anchor, f[4]) in late_set else 0.0 for f in picked_cooc])
        precision_topo = np.mean([1.0 if (anchor, f[4]) in late_set else 0.0 for f in picked_topo])
        diffs.append(float(precision_topo - precision_cooc))
        per_anchor.append({"anchor": int(anchor), "pool": len(pool),
                           "cooc": float(precision_cooc), "topo": float(precision_topo)})
    diffs = np.asarray(diffs)
    n = len(diffs)
    rng_boot = np.random.default_rng(SEED + 1)
    boot = diffs[rng_boot.integers(0, n, size=(BOOTSTRAP, n))].mean(axis=1)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    coverage = covered / len(anchors) if anchors else 0.0
    report = {
        "schema": "genrec.issue299.stage1/1",
        "anchors": len(anchors), "covered_anchors": covered, "coverage": coverage,
        "K": K, "paired_anchors": n,
        "mean_precision_cooc": float(np.mean([x["cooc"] for x in per_anchor])) if per_anchor else None,
        "mean_precision_topo": float(np.mean([x["topo"] for x in per_anchor])) if per_anchor else None,
        "paired_diff_mean": float(diffs.mean()) if n else None,
        "ci95": ci if n else None, "bootstrap": BOOTSTRAP, "seed": SEED,
        "min_coverage": MIN_COVERAGE,
        "gate_passed": bool(n > 0 and ci[0] > 0.0 and coverage >= MIN_COVERAGE),
    }
    (OUT / "STUDY_299.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
