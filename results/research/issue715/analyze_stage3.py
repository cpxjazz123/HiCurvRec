"""Issue #715: full Stage3 analysis from the archived decode trace."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphrecip_signedgeo_v2_rq"
GEN = sys.argv[1]
CAND = REPO / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments" / GEN
REFS = {
    "baseline_recip_500": REPO / "results/stage3_T5Train/TIGER_2018_graphrecip_rq/logs/Amazon_2018_Instruments/Dec-02-2026_22-11-59",
    "base_rq": REPO / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "r2_163": REPO / "results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24",
    "r2_123": REPO / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
}
METRICS = REPO / "results/research/issue715/stage2_metrics_r1.json"
S_RECIP = 2162


def _trace(path: Path) -> dict:
    with np.load(path / "decode_trace.npz", allow_pickle=True) as data:
        return {key: np.asarray(data[key]) for key in data.files
                if key not in ("identity_json", "summary_json")}


def _summary(trace: dict) -> dict:
    rows = len(trace["hit"])
    hit = trace["hit"].astype(bool)
    l1 = trace["L1_survived"].astype(bool)
    l2 = trace["L2_survived"].astype(bool)
    l3 = trace["L3_survived"].astype(bool)
    final = trace["sid_in_final"].astype(bool) if "sid_in_final" in trace else l3
    first = {
        "L1": int((~l1).sum()),
        "L2": int((l1 & ~l2).sum()),
        "L3": int((l2 & ~l3).sum()),
        "full_SID": int((l3 & ~hit).sum()),
    }
    return {
        "rows": rows, "hits": int(hit.sum()),
        "recall_at_10": float(hit.mean()),
        "first_loss": first,
        "zero_hit_share": {k: v / rows for k, v in first.items()},
        "conditional_L2_given_L1": float(l2[l1].mean()) if l1.any() else None,
        "conditional_L3_given_L2": float(l3[l2].mean()) if l2.any() else None,
        "conditional_hit_given_L3": float(hit[l3].mean()) if l3.any() else None,
        "zero_survival_share": {
            "L1": float((~l1).mean()), "L2": float((~l2).mean()),
            "L3": float((~l3).mean()), "full_SID": float((~final).mean()),
            "item": float((~hit).mean()),
        },
    }


def _paired(cand: dict, ref: dict) -> dict:
    ci = np.argsort(cand["global_row"])
    ri = np.argsort(ref["global_row"])
    if not np.array_equal(cand["global_row"][ci], ref["global_row"][ri]):
        raise ValueError("paired traces disagree on global rows")
    h = cand["hit"][ci].astype(bool)
    b = ref["hit"][ri].astype(bool)
    return {
        "candidate_hits": int(h.sum()), "reference_hits": int(b.sum()),
        "delta_hits": int(h.sum() - b.sum()), "delta_pp": float(100 * (h.mean() - b.mean())),
        "gained_rows": int((h & ~b).sum()), "lost_rows": int((~h & b).sum()),
    }


def main() -> None:
    cand = _trace(CAND)
    metrics = json.loads(METRICS.read_text())
    refs = {name: _trace(path) for name, path in REFS.items()}
    report = {
        "schema": "genrec.issue715.stage3_analysis/1",
        "candidate": str(CAND.relative_to(REPO)), "generation": GEN,
        "s_recip": S_RECIP,
        "candidate_summary": _summary(cand),
        "references": {name: _summary(trace) for name, trace in refs.items()},
        "paired": {name: _paired(cand, trace) for name, trace in refs.items()},
        "stage2": {
            "sid_sha256": metrics["sid_sha256"],
            "l1_hard_er": metrics["l1_hard_er"],
            "l1_pos_prefix_hit": metrics["l1_pos_prefix_hit"],
            "l1_neg_prefix_hit": metrics["l1_neg_prefix_hit"],
            "er": (metrics["l1_pos_prefix_hit"] / metrics["l1_neg_prefix_hit"]
                   if metrics["l1_neg_prefix_hit"] else None),
            "l3_collision": metrics["l3_collision"],
            "l3_refinement_gain_bits": metrics["l3_refinement_gain_bits"],
            "entropy_bits": metrics["entropy_bits"],
            "codebook_occupancy": metrics["codebook_occupancy"],
            "distinct_l2_prefixes": metrics["distinct_l2_prefixes"],
            "distinct_trigrams": metrics["distinct_trigrams"],
        },
        "activation": {},
    }
    final = json.loads((CAND / "test_final.json").read_text())
    report["test_final_recall@10"] = final["test_recall@10"]
    head = metrics.get("graph_head", {})
    stage2_run = metrics.get("run_id")
    trajectory = []
    if stage2_run:
        path = (REPO / "results/stage2_RQ-VAE/_runs" / stage2_run / ARM
                / "result/logs/training_metrics.jsonl")
        if path.is_file():
            trajectory = [json.loads(line) for line in path.read_text().splitlines()
                          if '"event": "train"' in line]
    active = [row for row in trajectory if row.get("graph_weight", 0.0) > 0.0]
    grads = [float(row.get("c_grad", 0.0)) for row in active]
    report["activated"] = bool(active) and all(value != 0.0 for value in grads)
    report["activation"] = {
        "stage2_run_id": stage2_run,
        "c_init": head.get("c_init"),
        "c_final": head.get("final_c"),
        "c_max": head.get("c_max"),
        "c_grad_zero_active_epochs": head.get("c_grad_zero_active_epochs"),
        "positive_calls": head.get("positive_calls"),
        "negative_calls": head.get("negative_calls"),
        "zero_calls": head.get("zero_calls"),
        "active_epochs": len(active),
        "c_cross_epoch": next((row["epoch"] for row in active
                               if float(row.get("curvature_c", 0.0)) > 0.0), None),
        "c_grad_min": min(grads) if grads else None,
        "c_grad_max": max(grads) if grads else None,
        "c_grad_all_active_nonzero": bool(grads) and all(value != 0.0 for value in grads),
        "metrics_path": str(path.relative_to(REPO)) if active else None,
    }
    out = REPO / "results/research/issue715/stage3_analysis.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": str(out), "hits": report["candidate_summary"]["hits"],
                      "paired": {k: v["delta_hits"] for k, v in report["paired"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
