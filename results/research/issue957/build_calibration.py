"""Issue #957: rebuild CALIBRATION.json from the three persisted Stage2/Stage3 metric records."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "results/research/issue957"
RUNS = [("R1", "Dec-09-2026_12-02-50", "r2:genrec/477/"),
        ("R2", "Dec-09-2026_12-39-53", "r2:genrec/478/"),
        ("R3", "Dec-09-2026_13-16-29", "r2:genrec/480/")]
out = []
for tag, gen, r2 in RUNS:
    m = json.loads((HERE / f"STAGE2_METRICS_{tag}.json").read_text())
    out.append({"tag": tag, "generation": gen, "hits": m["stage3"]["hits"],
                "recall_at_10": m["stage3"]["test_recall@10"], "sid_sha256": m["sid_sha256"],
                "stage3_checkpoint_sha256": m["stage3"]["checkpoint_sha256"],
                "l1_unique": m["l1_unique"], "l1_collision": m["l1_collision"],
                "prefix2_collision": m["prefix2_collision"], "triple_collision": m["triple_collision"],
                "l1_hard_er": m["l1_hard_er"], "l1_guard": m["l1_guard"],
                "stage2_run_id": m["stage2_run_id"], "r2": r2})
hits = sorted(r["hits"] for r in out)
payload = {
    "schema": "genrec.issue957.calibration/1",
    "arm": "TIGER_2018_graphffl_singlecard_calib_rq",
    "protocol": {"world_size": 1, "micro_batch": 1024, "grad_accumulation": 4,
                 "global_batch": 4096, "epochs": 1000, "seed": 42, "kmeans_random_state": 42,
                 "stage3": {"epochs": 150, "beam": 20, "single_card": True}},
    "runs": out,
    "range": {"min": hits[0], "median": hits[1], "max": hits[2], "span": hits[2] - hits[0]},
    "baseline_ref_single": hits[2], "S_single": hits[2] + 30,
    "disclosure": {"four_card_700": 2279.0, "v23": 2292, "issue683": 2321, "issue498": 2304},
    "caveat": "single-card ffl spread is large (283); S=max+30 follows the issue rule but is narrower than one run-to-run span",
}
(HERE / "CALIBRATION.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload["range"]), payload["baseline_ref_single"], payload["S_single"])
