"""Issue #545 single-run Stage3 analysis from the archived trace."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARM = "TIGER_2018_graphm3_curvdiff_rq"
SID = ROOT / ("results/stage2_RQ-VAE/_runs/stage2_289b7bbad1dd46cdb70844d82d65f6bc/"
              "TIGER_2018_graphm3_curvdiff_rq/result/item_sids.json")
METRICS = ROOT / ("results/research/issue545/stage2_metrics/"
                  "54d306482a2f8438d39eb827abbe9b1736f4d059a569a9fb6e225e48b8c89e6a.json")
LOG_ROOT = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
REFS = {
    "base_rq": ROOT / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "graphm3": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_rq/logs/Amazon_2018_Instruments/Dec-02-2026_19-35-59",
    "graphm3_gyrocompose": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_gyrocompose_rq/logs/Amazon_2018_Instruments/Dec-03-2026_14-55-14",
    "graphm3_gyrocurv2": ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_gyrocurv2_rq/logs/Amazon_2018_Instruments/Dec-03-2026_04-08-24",
    "graphwedge": ROOT / "results/stage3_T5Train/TIGER_2018_graphwedge_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-41-45",
    "graphm4": ROOT / "results/stage3_T5Train/TIGER_2018_graphm4_rq/logs/Amazon_2018_Instruments/Dec-02-2026_20-55-21",
    "graphffl": ROOT / "results/stage3_T5Train/TIGER_2018_graphffl_rq/logs/Amazon_2018_Instruments/Dec-02-2026_21-47-21",
    "r2_163": ROOT / "results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24",
    "r2_123": ROOT / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
}


def _generation() -> Path:
    ready = [p for p in LOG_ROOT.iterdir() if (p / "decode_trace.npz").is_file()]
    if not ready:
        raise SystemExit("no generation with decode_trace.npz under " + str(LOG_ROOT))
    return max(ready, key=lambda p: p.stat().st_mtime)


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
    cand_path = _generation()
    cand = _trace(cand_path)
    refs = {name: _trace(path) for name, path in REFS.items()}
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    validation = metrics["validation"]
    stats = json.loads((ROOT / "results/research/issue545/curvdiff_stats.json").read_text())
    report = {
        "schema": "genrec.issue545.stage3_analysis/1",
        "candidate": str(cand_path.relative_to(ROOT)),
        "references": {name: str(path.relative_to(ROOT)) for name, path in REFS.items()},
        "candidate_summary": _summary_of(cand),
        "reference_summary": {name: _summary_of(trace) for name, trace in refs.items()},
        "paired": {name: _paired(cand, trace) for name, trace in refs.items()},
        "stage2_er": {
            "l1_positive_hit_rate": validation.get("l1_positive_hit_rate"),
            "l1_negative_hit_probability": validation.get("l1_negative_hit_probability"),
            "l1_hard_er": validation.get("l1_hard_er"),
            "er": (validation.get("l1_positive_hit_rate") /
                   validation.get("l1_negative_hit_probability")
                   if validation.get("l1_negative_hit_probability") else None),
        },
        "catalogue": metrics.get("catalogue"),
        "encoding_changes_vs_r2_163": metrics.get("encoding_changes_vs_r2_163"),
        "curvature_embedding": {
            "curvatures": stats["curvatures"],
            "max_curvature": max(abs(v) for v in stats["curvatures"]),
            "gate": stats["audit"]["gate"],
            "heldout": stats["audit"]["audits"],
            "readout_audit_loss": metrics["readout"]["audit_loss"],
            "readout_audit_swap_delta": metrics["readout"]["audit_swap_delta"],
        },
        "y_sq_intermediates": {
            "status": "NOT_APPLICABLE",
            "reason": "CurvDiffEmbedRQ defines no square-cluster residual target; y_sq is a #485 mechanism variable",
        },
    }
    out = ROOT / "results/research/issue545/stage3_analysis.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "generation": cand_path.name,
                      "hits": report["candidate_summary"]["hits"],
                      "recall@10": report["candidate_summary"]["recall@10"],
                      "paired": {k: v["hit_difference"] for k, v in report["paired"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
