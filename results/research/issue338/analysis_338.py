"""Issue #338: attribute the dcb L1 sharing gains to the behavior-graph topology."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

ARMS = {
    123: {"arm": "TIGER_2018_beh_rq", "stage2": "stage2_dcb688995daf439fa1d4dbf6e7784253"},
    119: {"arm": "TIGER_2018_base_rq", "stage2": "stage2_d53fd9d9f0424bf7aa96268ca69b4f39"},
}
RNG = np.random.default_rng(42)
HOLDOUT = 0.2


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sid_rows(path: Path) -> np.ndarray:
    sid = json.loads(path.read_text())
    return np.array([[int(sid[str(i)][j]) for j in range(3)] for i in range(9922)], dtype=np.int64)


def main() -> int:
    graph = load_graph()
    fwd = graph.forward.tocsr()
    und = graph.undirected.tocsr()
    n = 9922
    # the pair multiplicity (the raw consecutive-pair counts) for the intensity strata
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    from collections import Counter
    mult = Counter()
    for r in train:
        h = [int(x) for x in r["seen_history"]]
        for a, b in zip(h[:-1], h[1:]):
            mult[(a, b)] += 1
        if h and r["target"] is not None:
            mult[(h[-1], int(r["target"]))] += 1
    valid = pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    anchors = np.array([int(r["seen_history"][-1]) for r in valid if r["seen_history"]], dtype=np.int64)
    targets = np.array([int(r["target"]) for r in valid if r["seen_history"]], dtype=np.int64)
    sids = {}
    for r2, spec in ARMS.items():
        path = REPO / "results/stage2_RQ-VAE/_runs" / spec["stage2"] / spec["arm"] / "result/item_sids.json"
        sids[r2] = sid_rows(path)
    # the #337 RNG sequence reproduced exactly (the same consumption order): the positive-pair
    # bootstraps (3 levels), the legal-negative sampling, the negative-pair bootstraps, then the
    # edge permutation — so the holdout split equals issue #337's.
    def boot_seq(x):
        means = np.asarray([float(x[RNG.integers(0, len(x), len(x))].mean()) for _ in range(2000)])
        return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    for level in (1, 2, 3):
        a_s = (sids[123][anchors, :level] == sids[123][targets, :level]).all(axis=1).astype(int)
        b_s = (sids[119][anchors, :level] == sids[119][targets, :level]).all(axis=1).astype(int)
        boot_seq(a_s - b_s)
    neg_sets = []
    for anchor, target in zip(anchors, targets):
        neighbours = set(und.indices[und.indptr[anchor]:und.indptr[anchor + 1]].tolist())
        pool = [x for x in range(n) if x not in neighbours and x != anchor and x != target]
        chosen = RNG.choice(pool, size=min(5, len(pool)), replace=False)
        neg_sets.append(chosen)
    neg_anchor = np.repeat(anchors, 5)
    neg_item = np.asarray(neg_sets).reshape(-1)
    for level in (1, 2, 3):
        na = (sids[123][neg_anchor, :level] == sids[123][neg_item, :level]).all(axis=1).astype(int)
        nb = (sids[119][neg_anchor, :level] == sids[119][neg_item, :level]).all(axis=1).astype(int)
        boot_seq(na - nb)
    # the behavior-edge holdout (the fixed 80/20 split, the seed 42)
    edge_list = []
    for i in range(n):
        for j in und.indices[und.indptr[i]:und.indptr[i + 1]]:
            if i < j:
                edge_list.append((i, int(j)))
    edges = np.asarray(edge_list, dtype=np.int64)
    order = RNG.permutation(len(edges))
    hold = edges[order[:int(len(edges) * HOLDOUT)]]

    def labels(a, b):
        """The multi-label topology features and the disjoint signature (the frozen precedence)."""
        direct_same = np.asarray(fwd[a, b]).ravel() > 0
        direct_rev = np.asarray(fwd[b, a]).ravel() > 0
        direct = direct_same | direct_rev
        fwd_t = fwd.T.tocsr()
        common_pred = np.asarray(fwd_t[a].multiply(fwd_t[b]).sum(axis=1)).ravel() > 0
        common_succ = np.asarray(fwd[a].multiply(fwd[b]).sum(axis=1)).ravel() > 0
        two_hop = (np.asarray((fwd @ fwd)[a, b]).ravel() > 0) | (np.asarray((fwd @ fwd)[b, a]).ravel() > 0)
        triangle = np.asarray((und @ und)[a, b]).ravel() > 0
        closed = direct & triangle
        signature = np.full(len(a), "none", dtype=object)
        # the frozen precedence: closed > direct(open) > two-hop chain > common pred > common succ > none
        signature[common_succ] = "open_common_successor"
        signature[common_pred] = "open_common_predecessor"
        signature[two_hop & ~direct] = "open_two_hop_chain"
        signature[direct & ~closed] = "open_direct_edge"
        signature[closed] = "closed_triangle"
        return {"direct_same": direct_same, "direct_rev": direct_rev, "direct": direct,
                "common_pred": common_pred, "common_succ": common_succ, "two_hop": two_hop,
                "triangle": triangle, "closed": closed, "signature": signature}

    def analyse(a, b, rows_labels, l1_shared):
        out = {}
        names = ("closed_triangle", "open_direct_edge", "open_two_hop_chain",
                 "open_common_predecessor", "open_common_successor", "none")
        dcb = l1_shared
        base = l1_shared  # the caller passes the per-arm shares
        for name in names:
            mask = rows_labels["signature"] == name
            if mask.sum() == 0:
                continue
            out[name] = {"pairs": int(mask.sum())}
        return out

    # the L1 shares for the two populations
    def share(rows, a, b):
        return (rows[a, 0] == rows[b, 0])
    l1_dcb = share(sids[123], anchors, targets)
    l1_base = share(sids[119], anchors, targets)
    lab = labels(anchors, targets)
    # the per-class contributions (the disjoint signatures; the additivity by construction)
    names = ("closed_triangle", "open_direct_edge", "open_two_hop_chain",
             "open_common_predecessor", "open_common_successor", "none")
    total = len(anchors)
    classes = {}
    for name in names:
        mask = lab["signature"] == name
        both = int(np.sum(mask & l1_dcb & l1_base))
        only_dcb = int(np.sum(mask & l1_dcb & ~l1_base))
        only_base = int(np.sum(mask & ~l1_dcb & l1_base))
        neither = int(np.sum(mask & ~l1_dcb & ~l1_base))
        net = only_dcb - only_base
        # the anchor-paired bootstrap of the within-class net lift and the contribution
        rng = np.random.default_rng(42)
        lifts, contributions = [], []
        idx_pool = np.flatnonzero(mask)
        for _ in range(2000):
            draw = idx_pool[rng.integers(0, len(idx_pool), len(idx_pool))]
            d = l1_dcb[draw].astype(int) - l1_base[draw].astype(int)
            lifts.append(float(d.mean()))
            contributions.append(float(d.sum()) / total)
        classes[name] = {"pairs": int(mask.sum()), "both": both, "only_dcb": only_dcb,
                         "only_base": only_base, "neither": neither, "net": net,
                         "within_net_lift": float((l1_dcb[mask].astype(int) - l1_base[mask].astype(int)).mean()) if mask.any() else None,
                         "contribution": float(net) / total,
                         "lift_ci95": [float(np.quantile(lifts, 0.025)), float(np.quantile(lifts, 0.975))],
                         "contribution_ci95": [float(np.quantile(contributions, 0.025)), float(np.quantile(contributions, 0.975))]}
    # the multi-label coverage
    coverage = {k: int(v.sum()) for k, v in lab.items() if isinstance(v, np.ndarray) and v.dtype == bool}
    # the holdout behavior-edge reproduction
    ha, hb = hold[:, 0], hold[:, 1]
    h_l1_dcb = share(sids[123], ha, hb); h_l1_base = share(sids[119], ha, hb)
    h_lab = labels(ha, hb)
    hold_classes = {}
    for name in names:
        mask = h_lab["signature"] == name
        if not mask.any():
            continue
        only_dcb = int(np.sum(mask & h_l1_dcb & ~h_l1_base)); only_base = int(np.sum(mask & ~h_l1_dcb & h_l1_base))
        hold_classes[name] = {"pairs": int(mask.sum()), "net": only_dcb - only_base,
                              "within_net_lift": float((h_l1_dcb[mask].astype(int) - h_l1_base[mask].astype(int)).mean()),
                              "contribution": float(only_dcb - only_base) / len(hold)}
    # the stratification: the pair intensity / the degree / the direction
    pair_count = np.array([mult.get((int(x), int(y)), 0) + mult.get((int(y), int(x)), 0)
                           for x, y in zip(anchors, targets)])
    deg = np.asarray(und.sum(axis=1)).ravel()
    strata = {}
    for label, mask in (("cooc_0", pair_count == 0), ("cooc_1", pair_count == 1),
                        ("cooc_2plus", pair_count >= 2),
                        ("deg_low", deg[anchors] <= np.quantile(deg, 1/3)),
                        ("deg_mid", (deg[anchors] > np.quantile(deg, 1/3)) & (deg[anchors] <= np.quantile(deg, 2/3))),
                        ("deg_high", deg[anchors] > np.quantile(deg, 2/3))):
        strata[label] = {"pairs": int(mask.sum()),
                         "delta": float((l1_dcb[mask].astype(int) - l1_base[mask].astype(int)).mean()) if mask.any() else None}
    report = {"schema": "genrec.issue338.analysis/1",
              "pairs": total, "l1_delta": float(l1_dcb.mean() - l1_base.mean()),
              "new_shared": int(np.sum(l1_dcb & ~l1_base)), "lost_shared": int(np.sum(~l1_dcb & l1_base)),
              "multi_label_coverage": coverage, "disjoint_classes": classes,
              "holdout_edges": int(len(hold)), "holdout_l1_delta": float(h_l1_dcb.mean() - h_l1_base.mean()),
              "holdout_classes": hold_classes, "strata": strata,
              "precedence": "closed_triangle > open_direct_edge > open_two_hop_chain > open_common_predecessor > open_common_successor > none",
              "graph": {"source": "assets/behavior_graph_2018", "directed_edges": int(fwd.nnz),
                        "undirected_edges": int(und.nnz // 2)},
              "sid_sha256": {str(r2): sha(REPO / "results/stage2_RQ-VAE/_runs" / ARMS[r2]["stage2"] / ARMS[r2]["arm"] / "result/item_sids.json") for r2 in ARMS}}
    (OUT / "ANALYSIS_338.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("pairs", "l1_delta", "new_shared", "lost_shared",
                                             "multi_label_coverage", "holdout_l1_delta")}, indent=1, default=str))
    for name, v in classes.items():
        print(name, v["pairs"], "net", v["net"], "lift", round(v["within_net_lift"], 5) if v["within_net_lift"] is not None else None,
              "contrib", round(v["contribution"], 5), "lift_ci", [round(x, 5) for x in v["lift_ci95"]])
    print("holdout:", {k: (v["pairs"], v["net"], round(v["within_net_lift"], 5)) for k, v in hold_classes.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
