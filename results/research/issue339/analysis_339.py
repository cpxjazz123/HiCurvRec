"""Issue #339: trace the closed-triangle L1 sharing into the Stage3 beam survival and recall."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

DCB = {"stage2": "stage2_dcb688995daf439fa1d4dbf6e7784253", "arm": "TIGER_2018_beh_rq",
       "stage3": "Nov-29-2026_19-23-18"}
BASE = {"stage2": "stage2_d53fd9d9f0424bf7aa96268ca69b4f39", "arm": "TIGER_2018_base_rq",
        "stage3": "Nov-29-2026_17-30-44"}
RNG = np.random.default_rng(42)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sid_rows(path: Path) -> np.ndarray:
    sid = json.loads(path.read_text())
    return np.array([[int(sid[str(i)][j]) for j in range(3)] for i in range(9922)], dtype=np.int64)


def main() -> int:
    graph = load_graph()
    fwd = graph.forward.tocsr(); und = graph.undirected.tocsr()
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["seen_history", "target"]).to_pylist()
    anchors = np.array([int(r["seen_history"][-1]) for r in test if r["seen_history"]], dtype=np.int64)
    targets = np.array([int(r["target"]) for r in test if r["seen_history"]], dtype=np.int64)
    sids = {}
    for name, spec in (("dcb", DCB), ("base", BASE)):
        sids[name] = sid_rows(REPO / "results/stage2_RQ-VAE/_runs" / spec["stage2"] / spec["arm"] / "result/item_sids.json")
    traces = {}
    for name, spec in (("dcb", DCB), ("base", BASE)):
        run = REPO / "results/stage3_T5Train" / spec["arm"] / "logs/Amazon_2018_Instruments" / spec["stage3"]
        traces[name] = {k: np.load(run / "decode_trace.npz", allow_pickle=False)[k]
                        for k in ("global_row", "L1_survived", "L2_survived", "L3_survived",
                                  "sid_in_final", "hit")}
        traces[name]["test_final"] = json.loads((run / "test_final.json").read_text())
    # the alignment by the stable sample identity (the global row = the test.parquet row)
    rows_test = np.arange(len(anchors))
    for name in traces:
        order = np.argsort(traces[name]["global_row"])
        assert np.array_equal(traces[name]["global_row"][order], rows_test), name
        for k in ("L1_survived", "L2_survived", "L3_survived", "sid_in_final", "hit"):
            traces[name][k] = traces[name][k][order]
    # the L1 sharing on the test pairs
    share = {name: (sids[name][anchors, 0] == sids[name][targets, 0]) for name in sids}
    # the #338 labels (the frozen precedence)
    direct_same = np.asarray(fwd[anchors, targets]).ravel() > 0
    direct_rev = np.asarray(fwd[targets, anchors]).ravel() > 0
    direct = direct_same | direct_rev
    fwd_t = fwd.T.tocsr()
    common_pred = np.asarray(fwd_t[anchors].multiply(fwd_t[targets]).sum(axis=1)).ravel() > 0
    common_succ = np.asarray(fwd[anchors].multiply(fwd[targets]).sum(axis=1)).ravel() > 0
    two_hop = (np.asarray((fwd @ fwd)[anchors, targets]).ravel() > 0) | (np.asarray((fwd @ fwd)[targets, anchors]).ravel() > 0)
    triangle = np.asarray((und @ und)[anchors, targets]).ravel() > 0
    closed = direct & triangle
    signature = np.full(len(anchors), "none", dtype=object)
    signature[common_succ] = "open_common_successor"
    signature[common_pred] = "open_common_predecessor"
    signature[two_hop & ~direct] = "open_two_hop_chain"
    signature[direct & ~closed] = "open_direct_edge"
    signature[closed] = "closed_triangle"
    # the sharing subclass
    sharing = np.where(share["dcb"] & ~share["base"], "only_dcb",
                       np.where(~share["dcb"] & share["base"], "only_base",
                                np.where(share["dcb"] & share["base"], "both", "neither")))
    # the per-cell outcomes
    hit_d = traces["dcb"]["hit"][rows_test]; hit_b = traces["base"]["hit"][rows_test]
    net = hit_d.astype(int) - hit_b.astype(int)
    def boot(x):
        means = np.asarray([float(x[RNG.integers(0, len(x), len(x))].mean()) for _ in range(2000)])
        return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    cells = {}
    for sig in ("closed_triangle", "open_direct_edge", "open_two_hop_chain",
                "open_common_predecessor", "open_common_successor", "none"):
        for cls in ("only_dcb", "only_base", "both", "neither"):
            mask = (signature == sig) & (sharing == cls)
            if mask.sum() == 0:
                continue
            cells[f"{sig}|{cls}"] = {
                "rows": int(mask.sum()), "hit_dcb": float(hit_d[mask].mean()),
                "hit_base": float(hit_b[mask].mean()),
                "hit_delta": float(net[mask].mean()), "hit_delta_ci95": boot(net[mask]),
                "net_hits": int(net[mask].sum()),
                "only_dcb_hit": int(np.sum(mask & (hit_d > 0) & (hit_b == 0))),
                "only_base_hit": int(np.sum(mask & (hit_b > 0) & (hit_d == 0))),
                "l1_in_beam_dcb": float(traces["dcb"]["L1_survived"][mask].mean()),
                "l1_in_beam_base": float(traces["base"]["L1_survived"][mask].mean()),
                "full_sid_dcb": float(traces["dcb"]["sid_in_final"][mask].mean()),
                "full_sid_base": float(traces["base"]["sid_in_final"][mask].mean())}
    total_net = int(net.sum())
    reconciliation = {"total_net_hits": total_net, "sum_cell_nets": int(sum(v["net_hits"] for v in cells.values())),
                      "recall_dcb": float(hit_d.mean()), "recall_base": float(hit_b.mean()),
                      "delta": float(hit_d.mean() - hit_b.mean()),
                      "delta_ci95": boot(net),
                      "test_final_recalls": {"dcb": traces["dcb"]["test_final"]["test_recall@10"],
                                             "base": traces["base"]["test_final"]["test_recall@10"]}}
    # the both-L1 conditional L2
    both_l1 = traces["dcb"]["L1_survived"].astype(bool) & traces["base"]["L1_survived"].astype(bool)
    conditional = {"rows": int(both_l1.sum()),
                   "l2_dcb": float(traces["dcb"]["L2_survived"][both_l1].mean()),
                   "l2_base": float(traces["base"]["L2_survived"][both_l1].mean())}
    # the first-drop distribution per arm
    def first_drop(t):
        return {"L1": int(np.sum(~t["L1_survived"].astype(bool))),
                "L2": int(np.sum(t["L1_survived"].astype(bool) & ~t["L2_survived"].astype(bool))),
                "L3": int(np.sum(t["L1_survived"].astype(bool) & t["L2_survived"].astype(bool)
                                 & ~t["L3_survived"].astype(bool))),
                "full": int(np.sum(t["L3_survived"].astype(bool) & (t["sid_in_final"] > 0)))}
    # the matched comparison: the closed-only_dcb vs the other topologies' only_dcb
    main_mask = (signature == "closed_triangle") & (sharing == "only_dcb")
    others = {"open_two_hop_chain": (signature == "open_two_hop_chain") & (sharing == "only_dcb"),
              "none": (signature == "none") & (sharing == "only_dcb"),
              "open_common_predecessor": (signature == "open_common_predecessor") & (sharing == "only_dcb")}
    matched = {}
    for name, mask in others.items():
        if mask.sum() == 0:
            continue
        matched[name] = {"rows": int(mask.sum()), "hit_delta_closed_main": float(net[main_mask].mean()),
                         "hit_delta_other": float(net[mask].mean())}
    report = {"schema": "genrec.issue339.analysis/1", "rows": int(len(anchors)),
              "signature_counts": {k: int(v) for k, v in Counter(signature).items()},
              "sharing_counts": {k: int(v) for k, v in Counter(sharing).items()},
              "reconciliation": reconciliation, "cells": cells,
              "conditional_l2_both_l1": conditional,
              "first_drop": {n: first_drop(traces[n]) for n in traces},
              "matched": matched,
              "dcb_sid_sha256": sha(REPO / "results/stage2_RQ-VAE/_runs" / DCB["stage2"] / DCB["arm"] / "result/item_sids.json"),
              "base_sid_sha256": sha(REPO / "results/stage2_RQ-VAE/_runs" / BASE["stage2"] / BASE["arm"] / "result/item_sids.json")}
    (OUT / "ANALYSIS_339.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("rows", "signature_counts", "sharing_counts")}, indent=1))
    print("recon:", {k: (round(v, 5) if isinstance(v, float) else (v if not isinstance(v, dict) else v)) for k, v in reconciliation.items()})
    print("first_drop:", report["first_drop"])
    print("conditional:", conditional)
    for k, v in cells.items():
        if k.startswith("closed_triangle") or k.startswith("open_two_hop") or k.startswith("none"):
            print(k, v["rows"], "net", v["net_hits"], "delta", round(v["hit_delta"], 4), "ci", [round(x, 4) for x in v["hit_delta_ci95"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
