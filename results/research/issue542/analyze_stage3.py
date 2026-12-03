"""Issue #542 single-run Stage3 analysis from the archived trace.

Compares the candidate with the content baseline and both graph references on the
same 24,772 rows.  No Stage3 score is read before the Stage2 layer record exists.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARM = "TIGER_2018_graphm3_gyrocompose_rq"
GEN = "Dec-03-2026_14-55-14"
CAND = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments" / GEN
REFS = {
    "base_rq": ROOT / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "graphm3": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_rq/logs/Amazon_2018_Instruments/Dec-02-2026_19-35-59",
    "graphm3_curv": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_curv_rq/logs/Amazon_2018_Instruments/Dec-03-2026_00-23-36",
    "graphm3_curv2": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_curv2_rq/logs/Amazon_2018_Instruments/Dec-03-2026_01-02-12",
    "graphm3_prodcurv": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_prodcurv_rq/logs/Amazon_2018_Instruments/Dec-03-2026_01-39-26",
    "graphm3_mobiusprod": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_mobiusprod_rq/logs/Amazon_2018_Instruments/Dec-03-2026_02-39-16",
    "graphm3_gyrocurv": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_gyrocurv_rq/logs/Amazon_2018_Instruments/Dec-03-2026_03-23-16",
    "graphm3_gyrocurv2": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_gyrocurv2_rq/logs/Amazon_2018_Instruments/Dec-03-2026_04-08-24",
    "graphm3_hiercurv": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_hiercurv_rq/logs/Amazon_2018_Instruments/Dec-03-2026_04-51-35",
    "graphm3_hiercurv2": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_hiercurv2_rq/logs/Amazon_2018_Instruments/Dec-03-2026_05-26-27",
    "graphm3_curvchart": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_curvchart_rq/logs/Amazon_2018_Instruments/Dec-03-2026_06-10-45",
    "graphwedge": ROOT / "results/stage3_T5Train/TIGER_2018_graphwedge_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-41-45",
    "graphm3w": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3w_rq/logs/Amazon_2018_Instruments/Dec-02-2026_23-09-30",
    "graphwedge": ROOT / "results/stage3_T5Train/TIGER_2018_graphwedge_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-41-45",
    "graphm4": ROOT / "results/stage3_T5Train/TIGER_2018_graphm4_rq/logs/Amazon_2018_Instruments/Dec-02-2026_20-55-21",
    "graphm34": ROOT / "results/stage3_T5Train/TIGER_2018_graphm34_rq/logs/Amazon_2018_Instruments/Dec-02-2026_21-22-27",
    "graphffl": ROOT / "results/stage3_T5Train/TIGER_2018_graphffl_rq/logs/Amazon_2018_Instruments/Dec-02-2026_21-47-21",
    "graphrecip": ROOT / "results/stage3_T5Train/TIGER_2018_graphrecip_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-11-59",
    "r2_163": ROOT / "results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24",
    "r2_123": ROOT / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
}
SID = ROOT / "results/stage2_RQ-VAE/_runs/stage2_7e6956ea75c9423f8fb15842b81ab9cf/TIGER_2018_graphm3_gyrocompose_rq/result/item_sids.json"
METRICS = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphm3_gyrocompose_rq/stage2_metrics/dfaeb762864ee895939d81f5ec42eca1c8d07d9e0ef180a78d2698d1fecd8cd2.json"


def _trace(path: Path) -> dict:
    with np.load(path / "decode_trace.npz", allow_pickle=True) as data:
        return {key: np.asarray(data[key]) for key in data.files
                if key not in ("identity_json", "summary_json")}


def _summary_of(trace: dict) -> dict:
    rows = len(trace["hit"])
    l1 = int(trace["L1_survived"].sum())
    l2 = int(trace["L2_survived"].sum())
    l3 = int(trace["L3_survived"].sum())
    final20 = int(((trace["hit"] == 1) & (trace["sid_in_final"] == 1)).sum())
    counts = {"L1": rows - l1, "L2": l1 - l2, "L3": l2 - l3,
              "full_SID": l3 - final20, "item_hit": rows - int(trace["hit"].sum())}
    ranks = trace["L1_rank"][trace["L1_rank"] >= 0]
    return {
        "n": rows,
        "hits": int(trace["hit"].sum()),
        "recall@10": float(trace["hit"].mean()),
        "first_failure_counts": counts,
        "first_failure_share": {k: v / rows for k, v in counts.items()},
        "zero_hit_share_by_level": {
            "L1": 1.0 - l1 / rows, "L2": 1.0 - l2 / rows, "L3": 1.0 - l3 / rows,
            "full_SID": 1.0 - final20 / rows, "item": 1.0 - int(trace["hit"].sum()) / rows,
        },
        "conditional_survival": {
            "L2_given_L1": l2 / l1 if l1 else None,
            "L3_given_L2": l3 / l2 if l2 else None,
            "full_given_L3": (l3 - final20) / l3 if l3 else None,
        },
        "l1_margin": {"mean_rank": float(ranks.mean()) if len(ranks) else None,
                      "median_rank": float(np.median(ranks)) if len(ranks) else None,
                      "rank_lt20_share": float((ranks < 20).mean()) if len(ranks) else None},
    }


def _paired(cand: dict, ref: dict) -> dict:
    hits = np.asarray(cand["hit"], dtype=bool)
    base = np.asarray(ref["hit"], dtype=bool)
    if len(hits) != len(base):
        raise ValueError("paired traces disagree on row count")
    return {
        "hits_candidate": int(hits.sum()), "hits_reference": int(base.sum()),
        "hit_difference": int(hits.sum() - base.sum()),
        "pp_difference": float(hits.mean() - base.mean()),
        "candidate_only": int((hits & ~base).sum()),
        "reference_only": int((~hits & base).sum()),
        "lost_rows": [int(i) for i in np.flatnonzero(~hits & base)[:20]],
        "gained_rows": [int(i) for i in np.flatnonzero(hits & ~base)[:20]],
    }


def main() -> None:
    if "PENDING" in (str(CAND), str(METRICS)):
        raise SystemExit("fill GEN and METRICS before running")
    cand = _trace(CAND)
    refs = {name: _trace(path) for name, path in REFS.items()}
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    validation = metrics["validation"]
    report = {
        "schema": "genrec.issue542.stage3_analysis/1",
        "candidate": str(CAND.relative_to(ROOT)),
        "references": {name: str(path.relative_to(ROOT)) for name, path in REFS.items()},
        "candidate_summary": _summary_of(cand),
        "reference_summary": {name: _summary_of(trace) for name, trace in refs.items()},
        "paired": {name: _paired(cand, trace) for name, trace in refs.items()},
        "stage2_er": {
            "l1_positive_hit_rate": validation.get("l1_positive_hit_rate"),
            "l1_negative_hit_probability": validation.get("l1_negative_hit_probability"),
            "l1_hard_er": validation.get("l1_hard_er"),
        },
        "catalogue": metrics.get("catalogue"),
        "graph_audit": metrics.get("graph_audit"),
        "encoding_changes_vs_r2_163": metrics.get("encoding_changes_vs_r2_163"),
    }
    run_id = SID.parents[2].name
    run_root = ROOT / "results/stage2_RQ-VAE" / "_runs" / run_id / METRICS.parent.parent.name / "result"
    head_path = run_root / "graphcoord_head.json"
    curvature = None
    trajectory = []
    if head_path.is_file():
        head = json.loads(head_path.read_text(encoding="utf-8"))
        curvature = head.get("curvature_stats")
        metrics_file = run_root / "logs" / "training_metrics.jsonl"
        if metrics_file.is_file():
            for line in metrics_file.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "curvatures" in record:
                    trajectory.append({
                        "epoch": record.get("epoch"),
                        "curvatures": record.get("curvatures"),
                        "gamma": record.get("gamma"),
                    })
    report["curvature"] = {
        "final": curvature,
        "trajectory": trajectory,
        "epochs_recorded": len(trajectory),
    }
    out = ROOT / "results/research/issue542/stage3_analysis.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "hits": report["candidate_summary"]["hits"],
                      "paired": {k: v["hit_difference"] for k, v in report["paired"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
