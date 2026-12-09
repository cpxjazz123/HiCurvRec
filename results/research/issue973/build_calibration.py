"""Issue #973: rebuild CALIBRATION.json from the three base_rq single-card metric records."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "results/research/issue973"
RUNS = [("R1", "Dec-09-2026_16-22-36", "r2:genrec/486/"),
        ("R2", "Dec-09-2026_16-58-48", "r2:genrec/487/"),
        ("R3", "Dec-09-2026_17-33-51", "r2:genrec/488/")]
out = []
for tag, gen, r2 in RUNS:
    m = json.loads((HERE / f"STAGE2_METRICS_{tag}.json").read_text())
    out.append({"tag": tag, "generation": gen, "hits": m["stage3"]["hits"],
                "recall_at_10": m["stage3"]["test_recall@10"],
                "recall_at_5": m["stage3"].get("test_recall@5"),
                "ndcg_at_10": m["stage3"].get("ndcg@10"),
                "sid_sha256": m["sid_sha256"],
                "stage3_checkpoint_sha256": m["stage3"]["checkpoint_sha256"],
                "l1_unique": m["l1_unique"], "l1_collision": m["l1_collision"],
                "prefix2_collision": m["prefix2_collision"], "triple_collision": m["triple_collision"],
                "l1_hard_er": m["l1_hard_er"], "l1_guard": m["l1_guard"],
                "stage2_run_id": m["stage2_run_id"], "r2": r2})
hits = sorted(r["hits"] for r in out)
payload = {
    "schema": "genrec.issue973.calibration/1",
    "arm": "TIGER_2018_base_rq_singlecard_calib_rq",
    "protocol": {"world_size": 1, "micro_batch": 4096, "grad_accumulation": 1,
                 "global_batch": 4096, "epochs": 1000, "seed": 42, "kmeans_random_state": 42,
                 "stage3": {"epochs": 150, "beam": 20, "single_card": True}},
    "protocol_evidence": {"historical_run": "stage2_d53fd9d9f0424bf7aa96268ca69b4f39",
                          "historical_train_start": {"world_size": 1, "batch_size_per_rank": 4096,
                                                     "total_batch_size": 4096},
                          "historical_hits": 2093, "historical_recall_at_10": 0.08449055385112224,
                          "issue_premise_four_card": False,
                          "note": "history was already single-card micro 4096; this calibration exactly matches it"},
    "runs": out,
    "range": {"min": hits[0], "median": hits[1], "max": hits[2], "span": hits[2] - hits[0]},
    "baseline_ref_single": hits[2], "S_single": hits[2] + 30,
    "caveat": "span 367 dwarfs the +30 margin; S_single is the issue-defined reference, not a significance threshold",
}
(HERE / "CALIBRATION.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload["range"]), payload["baseline_ref_single"], payload["S_single"])
