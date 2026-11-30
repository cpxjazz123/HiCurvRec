"""Issue #340: the candidate vs the matched control — the recall and the closed-triangle L2 mechanism."""
from __future__ import annotations

import json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph

ARMS = {"hardT": "results/stage3_T5Train/TIGER_2018_hardT_rq/logs/Amazon_2018_Instruments/Nov-30-2026_14-03-16",
        "hardC": "results/stage3_T5Train/TIGER_2018_hardC_rq/logs/Amazon_2018_Instruments/Nov-30-2026_14-17-55"}
RNG = np.random.default_rng(42)


def main() -> int:
    graph = load_graph(); fwd = graph.forward.tocsr(); und = graph.undirected.tocsr()
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["seen_history", "target"]).to_pylist()
    anchors = np.array([int(r["seen_history"][-1]) for r in test if r["seen_history"]], dtype=np.int64)
    targets = np.array([int(r["target"]) for r in test if r["seen_history"]], dtype=np.int64)
    traces = {}
    for name, run in ARMS.items():
        # the DDP eval writes four per-rank prediction shards; no decode_trace.npz (the existing
        # trace producer assumes the single-file rank0 dump and refuses the shards).
        rows = {}
        for shard in sorted((REPO / run / "predictions").glob("rank*.jsonl")):
            for line in shard.open():
                rec = json.loads(line)
                rows[int(rec["global_row"])] = rec
        gr = np.array(sorted(rows))
        assert np.array_equal(gr, np.arange(len(anchors))), (name, len(gr))
        recs = [rows[int(i)] for i in gr]
        hit = np.array([int(int(r["target_item"]) in [int(e["item"]) for e in r["topk"][:10]]) for r in recs])
        def survive(r, level):
            tgt = [int(x) for x in r["target_sid"][:level]]
            return int(any([int(x) for x in e["sid_canonical"][:level]] == tgt for e in r["topk"]))
        l1 = np.array([survive(r, 1) for r in recs])
        l2 = np.array([survive(r, 2) for r in recs])
        l3 = np.array([survive(r, 3) for r in recs])
        full = np.array([survive(r, 4) for r in recs])
        traces[name] = {"global_row": gr, "L1_survived": l1.astype(bool), "L2_survived": l2.astype(bool),
                        "L3_survived": l3.astype(bool), "sid_in_final": full, "hit": hit,
                        "test_final": json.loads((REPO / run / "test_final.json").read_text())}
    # the #338/#339 closed-triangle signature on the test pairs
    direct = np.asarray(fwd[anchors, targets]).ravel() > 0
    tri = (und @ und).tocsr()
    closed = direct & (np.asarray(tri[anchors, targets]).ravel() > 0)
    # the SID L1 sharing under the frozen reference SID (a4aae887)
    sid = json.loads((REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json").read_text())
    l1 = np.array([int(sid[str(i)][0]) for i in range(9922)])
    share = l1[anchors] == l1[targets]
    # the overall paired recall
    hit_t = traces["hardT"]["hit"].astype(float); hit_c = traces["hardC"]["hit"].astype(float)
    diff = hit_t - hit_c
    def boot(x):
        means = np.asarray([float(x[RNG.integers(0, len(x), len(x))].mean()) for _ in range(2000)])
        return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    overall = {"rows": int(len(diff)), "recall_t": float(hit_t.mean()), "recall_c": float(hit_c.mean()),
               "delta": float(diff.mean()), "delta_ci95": boot(diff),
               "net_hits": int(diff.sum())}
    # the mechanism metric: the closed-triangle rows where both arms keep the true L1
    both_l1 = traces["hardT"]["L1_survived"].astype(bool) & traces["hardC"]["L1_survived"].astype(bool)
    tri_mask = closed & both_l1
    l2_t = traces["hardT"]["L2_survived"][tri_mask].astype(float)
    l2_c = traces["hardC"]["L2_survived"][tri_mask].astype(float)
    mech = {"closed_rows": int(closed.sum()), "both_l1_rows": int(tri_mask.sum()),
            "coverage_of_triangle": float(tri_mask.sum() / max(1, closed.sum())),
            "l2_t": float(l2_t.mean()) if len(l2_t) else None,
            "l2_c": float(l2_c.mean()) if len(l2_c) else None,
            "l2_delta": float((l2_t - l2_c).mean()) if len(l2_t) else None,
            "l2_delta_ci95": boot(l2_t - l2_c) if len(l2_t) else None}
    # the whole triangle subgroup's stepwise + net hits
    whole = {"rows": int(closed.sum()),
             "l1_t": float(traces["hardT"]["L1_survived"][closed].mean()),
             "l1_c": float(traces["hardC"]["L1_survived"][closed].mean()),
             "l2_t": float(traces["hardT"]["L2_survived"][closed].mean()),
             "l2_c": float(traces["hardC"]["L2_survived"][closed].mean()),
             "full_t": float(traces["hardT"]["sid_in_final"][closed].mean()),
             "full_c": float(traces["hardC"]["sid_in_final"][closed].mean()),
             "net_hits": int(diff[closed].sum())}
    # the disjoint topology reconciliation (the #339 signatures on the candidate pairs)
    fwd_t = fwd.T.tocsr()
    common_pred = np.asarray(fwd_t[anchors].multiply(fwd_t[targets]).sum(axis=1)).ravel() > 0
    common_succ = np.asarray(fwd[anchors].multiply(fwd[targets]).sum(axis=1)).ravel() > 0
    two_hop = (np.asarray((fwd @ fwd)[anchors, targets]).ravel() > 0) | (np.asarray((fwd @ fwd)[targets, anchors]).ravel() > 0)
    signature = np.full(len(anchors), "none", dtype=object)
    signature[common_succ] = "open_common_successor"
    signature[common_pred] = "open_common_predecessor"
    signature[two_hop & ~direct] = "open_two_hop_chain"
    signature[direct & ~closed] = "open_direct_edge"
    signature[closed] = "closed_triangle"
    cells = {}
    for name in ("closed_triangle", "open_direct_edge", "open_two_hop_chain",
                 "open_common_predecessor", "open_common_successor", "none"):
        for cls, mask in (("only_T", share), ("only_C", ~share)):
            m = (signature == name) & mask
            if m.sum() == 0:
                continue
            cells[f"{name}|{cls}"] = {"rows": int(m.sum()), "net_hits": int(diff[m].sum())}
    report = {"schema": "genrec.issue340.eval/1", "overall": overall, "mechanism": mech,
              "triangle_whole": whole, "cells": cells,
              "sum_cell_nets": int(sum(v["net_hits"] for v in cells.values())),
              "test_final_recalls": {k: traces[k]["test_final"]["test_recall@10"] for k in traces}}
    (OUT / "EVAL_340.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
