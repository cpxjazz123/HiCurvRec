"""Issue #337: behavior-pair prefix retention — dcb68899 vs the native base (R2 123 vs 119)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "results/research/issue306"))
from tools.issue252 import layer_metrics as lm  # noqa: E402
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("eval306", REPO / "results/research/issue306/eval306.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)  # noqa: E402
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

ARMS = {
    123: {"arm": "TIGER_2018_beh_rq", "stage2": "stage2_dcb688995daf439fa1d4dbf6e7784253", "sid16": "a4aae887"},
    119: {"arm": "TIGER_2018_base_rq", "stage2": "stage2_d53fd9d9f0424bf7aa96268ca69b4f39", "sid16": "c2421a21"},
}
NEG_PER_ANCHOR = 5
HOLDOUT_SHARE = 0.2
SEED = 42
RNG = np.random.default_rng(SEED)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sid_rows(path: Path) -> np.ndarray:
    sid = json.loads(path.read_text())
    return np.array([[int(sid[str(i)][j]) for j in range(3)] for i in range(9922)], dtype=np.int64)


def main() -> int:
    valid = pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    examples = [{"history": list(r["seen_history"]), "seen_history": list(r["seen_history"]),
                 "target": int(r["target"])} for r in valid if r["seen_history"]]
    graph = load_graph()
    und = graph.undirected
    report = {"schema": "genrec.issue337.analysis/1", "arms": {}}
    sids = {}
    for r2, spec_arm in ARMS.items():
        path = REPO / "results/stage2_RQ-VAE/_runs" / spec_arm["stage2"] / spec_arm["arm"] / "result/item_sids.json"
        rows = sid_rows(path)
        sid = sha(path)
        sids[r2] = rows
        cat = lm.catalogue_metrics(rows)
        valm = lm.validation_metrics(rows, examples)
        report["arms"][str(r2)] = {"arm": spec_arm["arm"], "stage2": spec_arm["stage2"],
                                   "sid_sha256": sid, "l3_collision": cat["l3_collision"],
                                   "l2_prefixes": cat["distinct_l2_prefixes"],
                                   "validation": {k: valm.get(k) for k in (
                                       "positive_prefix_hit_rate", "negative_prefix_hit_rate",
                                       "positive_survival_l2", "negative_survival_l2")}}
    # the #308 initial values to verify
    expected = {123: {"l1_p": 0.153439, "n": 0.007450, "collision": 0.046362, "l2_ret": 0.058171},
                119: {"l1_p": 0.092161, "n": 0.009135, "collision": 0.082544, "l2_ret": 0.035928}}
    for r2 in ARMS:
        v = report["arms"][str(r2)]["validation"]
        got = {k: v.get(k) for k in ("positive_prefix_hit_rate", "negative_prefix_hit_rate")}
        report["arms"][str(r2)]["expected_308"] = expected[r2]
        print(r2, "P", got["positive_prefix_hit_rate"], "N", got["negative_prefix_hit_rate"],
              "collision", report["arms"][str(r2)]["l3_collision"])
    # the identical positive pairs (valid anchor -> target): shared L1 / L1-L2 / full
    anchors = np.array([int(r["seen_history"][-1]) for r in examples], dtype=np.int64)
    targets = np.array([int(r["target"]) for r in examples], dtype=np.int64)
    def share(rows, level):
        return (rows[anchors, :level] == rows[targets, :level]).all(axis=1)
    pair_report = {}
    for level, name in ((1, "L1"), (2, "L1_L2"), (3, "full")):
        a_share = share(sids[123], level).astype(int)
        b_share = share(sids[119], level).astype(int)
        diff = a_share - b_share
        keep = np.ones(len(diff), dtype=bool)
        def boot(x):
            means = np.asarray([float(x[RNG.integers(0, len(x), len(x))].mean()) for _ in range(2000)])
            return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
        pair_report[name] = {
            "dcb_share": float(a_share.mean()), "base_share": float(b_share.mean()),
            "delta": float(diff.mean()), "delta_ci95": boot(diff),
            "never_to_shared": int(np.sum((b_share == 0) & (a_share == 1))),
            "shared_to_never": int(np.sum((b_share == 1) & (a_share == 0))),
            "unchanged": int(np.sum(a_share == b_share))}
    report["positive_pairs"] = pair_report
    # the conditional L2 given the shared L1
    l1_shared = share(sids[123], 1) & share(sids[119], 1)
    report["conditional_l2_given_both_l1"] = {
        "rows": int(l1_shared.sum()),
        "dcb_l2": float(share(sids[123], 2)[l1_shared].mean()),
        "base_l2": float(share(sids[119], 2)[l1_shared].mean())}
    # the legal negatives: for each anchor, the non-neighbour, non-self, non-target items
    neg_sets = []
    for anchor, target in zip(anchors, targets):
        neighbours = set(und.indices[und.indptr[anchor]:und.indptr[anchor + 1]].tolist())
        pool = [x for x in range(9922) if x not in neighbours and x != anchor and x != target]
        chosen = RNG.choice(pool, size=min(NEG_PER_ANCHOR, len(pool)), replace=False)
        neg_sets.append(chosen)
    neg_items = np.array(neg_sets)
    neg_anchor = np.repeat(anchors, NEG_PER_ANCHOR)
    neg_item = neg_items.reshape(-1)
    neg_report = {}
    for level, name in ((1, "L1"), (2, "L1_L2"), (3, "full")):
        a = (sids[123][neg_anchor, :level] == sids[123][neg_item, :level]).all(axis=1).astype(int)
        b = (sids[119][neg_anchor, :level] == sids[119][neg_item, :level]).all(axis=1).astype(int)
        d = a - b
        means = np.asarray([float(d[RNG.integers(0, len(d), len(d))].mean()) for _ in range(2000)])
        neg_report[name] = {"dcb_share": float(a.mean()), "base_share": float(b.mean()),
                            "delta": float(d.mean()),
                            "delta_ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}
    report["negative_pairs"] = neg_report
    # the behavior edges: the 2018 graph edges, the fixed 80/20 holdout (the seed 42)
    rows_edges = []
    for i in range(9922):
        nb = und.indices[und.indptr[i]:und.indptr[i + 1]]
        for j in nb:
            if i < j:
                rows_edges.append((i, int(j)))
    edges = np.asarray(rows_edges, dtype=np.int64)
    order = RNG.permutation(len(edges))
    n_hold = int(len(edges) * HOLDOUT_SHARE)
    hold = edges[order[:n_hold]]
    fit = edges[order[n_hold:]]
    edge_report = {}
    for name, edge_set in (("holdout", hold), ("fit", fit)):
        e_a, e_b = edge_set[:, 0], edge_set[:, 1]
        res = {}
        for level, lname in ((1, "L1"), (2, "L1_L2"), (3, "full")):
            a = (sids[123][e_a, :level] == sids[123][e_b, :level]).all(axis=1).astype(int)
            b = (sids[119][e_a, :level] == sids[119][e_b, :level]).all(axis=1).astype(int)
            d = a - b
            means = np.asarray([float(d[RNG.integers(0, len(d), len(d))].mean()) for _ in range(2000)])
            res[lname] = {"dcb_share": float(a.mean()), "base_share": float(b.mean()),
                          "delta": float(d.mean()),
                          "delta_ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}
        edge_report[name] = {"edges": int(len(edge_set)), "levels": res}
    report["behavior_edges"] = edge_report
    (OUT / "ANALYSIS_337.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"positive": pair_report, "negative": neg_report,
                      "edges_holdout": edge_report["holdout"], "edges_fit": edge_report["fit"]}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
