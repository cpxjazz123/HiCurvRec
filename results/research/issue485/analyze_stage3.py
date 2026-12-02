"""Issue #485 single-run Stage3 analysis from the archived trace.

No Stage3 score is read before the Stage2 record exists; this script only compares
the candidate's same-run trace with the two frozen references on identical rows.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARM = "TIGER_2018_graphsq_rq"
CAND = RESULT3 = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments/Dec-02-2026_18-55-00"
REF163 = ROOT / "results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24"
REF123 = ROOT / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"
SID = ROOT / "results/stage2_RQ-VAE/_runs/stage2_issue485_r1/TIGER_2018_graphsq_rq/result/item_sids.json"
SQ_TARGET = ROOT / "results/research/issue485/square_cluster_target.npz"
METRICS = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphsq_rq/stage2_metrics/5c22f22a4976bc981a22ca96aa61f53c27567861c5522f547378bbac82dba7dd.json"


def _trace(path: Path) -> dict:
    with np.load(path / "decode_trace.npz", allow_pickle=True) as data:
        return {key: np.asarray(data[key]) for key in data.files if key not in ("identity_json", "summary_json")}


def _summary(path: Path) -> dict:
    with np.load(path / "decode_trace.npz", allow_pickle=True) as data:
        return json.loads(str(data["summary_json"]))


def _summary_of(trace: dict) -> dict:
    rows = len(trace["hit"])
    l1 = int(trace["L1_survived"].sum())
    l2 = int(trace["L2_survived"].sum())
    l3 = int(trace["L3_survived"].sum())
    final20 = int(((trace["hit"] == 1) & (trace["sid_in_final"] == 1)).sum())
    counts = {
        "L1": rows - l1,
        "L2": l1 - l2,
        "L3": l2 - l3,
        "full_SID": l3 - final20,
        "item_hit": rows - int(trace["hit"].sum()),
    }
    ranks = trace["L1_rank"][trace["L1_rank"] >= 0]
    return {
        "n": rows,
        "hits": int(trace["hit"].sum()),
        "recall@10": float(trace["hit"].mean()),
        "first_failure_counts": counts,
        "first_failure_share": {k: v / rows for k, v in counts.items()},
        "zero_hit_share_by_level": {
            "L1": 1.0 - l1 / rows,
            "L2": 1.0 - l2 / rows,
            "L3": 1.0 - l3 / rows,
            "full_SID": 1.0 - final20 / rows,
            "item": 1.0 - int(trace["hit"].sum()) / rows,
        },
        "conditional_survival": {
            "L2_given_L1": l2 / l1 if l1 else None,
            "L3_given_L2": l3 / l2 if l2 else None,
            "full_given_L3": (l3 - final20) / l3 if l3 else None,
        },
        "l1_margin": {
            "mean_rank": float(ranks.mean()),
            "median_rank": float(np.median(ranks)),
            "rank_lt20_share": float((ranks < 20).mean()),
        },
    }


def _paired(cand: dict, ref: dict) -> dict:
    hits = np.asarray(cand["hit"], dtype=bool)
    base = np.asarray(ref["hit"], dtype=bool)
    if len(hits) != len(base):
        raise ValueError("paired traces disagree on row count")
    return {
        "hits_candidate": int(hits.sum()),
        "hits_reference": int(base.sum()),
        "hit_difference": int(hits.sum() - base.sum()),
        "pp_difference": float(hits.mean() - base.mean()),
        "candidate_only": int((hits & ~base).sum()),
        "reference_only": int((~hits & base).sum()),
        "lost_rows": [int(i) for i in np.flatnonzero(~hits & base)[:20]],
        "gained_rows": [int(i) for i in np.flatnonzero(hits & ~base)[:20]],
    }


def _y_groups(trace: dict, sid: dict, target: dict) -> dict:
    y = np.asarray(target["y"], dtype=np.float64)
    valid = np.asarray(target["valid"], dtype=bool)
    items = np.asarray(trace["target_item"], dtype=np.int64)
    yv = y[items]
    finite = valid[items]
    q1, q2 = np.quantile(yv[finite], [1 / 3, 2 / 3])
    groups = {
        "low": finite & (yv <= q1),
        "mid": finite & (yv > q1) & (yv <= q2),
        "high": finite & (yv > q2),
    }
    out = {}
    for name, mask in groups.items():
        out[name] = {
            "rows": int(mask.sum()),
            "L1_survival": float(np.asarray(trace["L1_survived"])[mask].mean()),
            "L2_survival": float(np.asarray(trace["L2_survived"])[mask].mean()),
            "recall@10": float(np.asarray(trace["hit"])[mask].mean()),
        }
    # L2 within-code heterogeneity of the square target over the catalogue.
    rows = [sid[str(i)] for i in range(len(sid))]
    codes = np.asarray([row[1] for row in rows], dtype=np.int64)
    within = []
    for code in np.unique(codes):
        mask = valid & (codes == code)
        if int(mask.sum()) >= 2:
            within.append(float(np.var(y[mask])))
    return {"quantile_groups": out, "l2_within_code_y_var_mean": float(np.mean(within)) if within else None,
            "l2_codes_with_at_least_2_valid": len(within)}


def main() -> None:
    cand = _trace(CAND)
    ref163 = _trace(REF163)
    ref123 = _trace(REF123)
    sid = json.loads(SID.read_text(encoding="utf-8"))
    with np.load(SQ_TARGET, allow_pickle=False) as data:
        target = {k: np.asarray(data[k]) for k in ("y", "valid")}
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    validation = metrics["validation"]
    report = {
        "schema": "genrec.issue485.stage3_analysis/1",
        "candidate": str(CAND.relative_to(ROOT)),
        "reference": {"r2_163": str(REF163.relative_to(ROOT)),
                      "r2_123": str(REF123.relative_to(ROOT))},
        "candidate_summary": _summary_of(cand),
        "reference_summary": {"r2_163": _summary_of(ref163), "r2_123": _summary_of(ref123)},
        "paired_vs_r2_163": _paired(cand, ref163),
        "paired_vs_r2_123": _paired(cand, ref123),
        "stage2_er": {
            "l1_positive_hit_rate": validation.get("l1_positive_hit_rate"),
            "l1_negative_hit_probability": validation.get("l1_negative_hit_probability"),
            "l1_hard_er": validation.get("l1_hard_er"),
        },
        "square_target": {
            "path": str(SQ_TARGET.relative_to(ROOT)),
            "sha256": metrics.get("sq_audit", {}).get("target_sha256"),
            "audit_loss": metrics.get("sq_audit", {}).get("audit_loss"),
            "audit_swap_delta": metrics.get("sq_audit", {}).get("audit_swap_delta"),
            **_y_groups(cand, sid, target),
        },
    }
    out = ROOT / "results/research/issue485/stage3_analysis.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "candidate": report["candidate_summary"],
                      "vs163": report["paired_vs_r2_163"]}, indent=2))


if __name__ == "__main__":
    main()
