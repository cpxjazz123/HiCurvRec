#!/usr/bin/env python3
"""Issue #835: manual layered SID record for the DRQ-VAE+CL v2 run (CLAUDE.md §63).

Mirrors the frozen definitions in tools/issue252/layer_metrics.py against the
2018 inputs; the post-refit O_pi/K_eff are read from the run's own train_end
drq_diagnostics (the residual K-Means export), not recomputed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402

RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_9da6884491a44f538ec2f9cec28a1276/TIGER_2018_resid_rq"
ARM = "TIGER_2018_resid_rq"
RESULT = RUN / "result"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    sid = RESULT / "item_sids.json"
    payload = json.loads(sid.read_text())
    keys = sorted(map(int, payload))
    rows = np.asarray([payload[str(i)][:3] for i in keys], dtype=np.int64)
    catalogue = catalogue_metrics(rows)
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    validation = validation_metrics(rows, examples)
    metrics_rows = [json.loads(line) for line in
                    (RESULT / "logs/training_metrics.jsonl").read_text().splitlines()
                    if line.strip()]
    end = next(row for row in metrics_rows if row.get("event") == "train_end")
    start = next(row for row in metrics_rows if row.get("event") == "train_start")
    last_train = [row for row in metrics_rows if row.get("event") == "train"][-1]
    diagnostics = end["diagnostics"]
    levels = diagnostics["levels"]
    digest = sha256(sid)
    record = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN.parent.name,
        "sid": {"path": str(sid), "sha256": digest},
        "stage2_run_id": RUN.parent.name,
        "sid_path": str(sid),
        "sid_sha256": digest,
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "valid_input": str(valid),
        "valid_input_sha256": sha256(valid),
        "items": catalogue["items"],
        "pairs": validation["rows"],
        "l1_hard_er": validation["l1_hard_er"],
        "l1_positive_hit_rate": validation["l1_positive_hit_rate"],
        "l1_negative_hit_probability": validation["l1_negative_hit_probability"],
        "l1_distinct": catalogue["codebook_occupancy"][0],
        "distinct_l2_prefixes": catalogue["distinct_l2_prefixes"],
        "distinct_l3_triples": catalogue["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "l3_collision": catalogue["l3_collision"],
        "l4_collision": None,
        "l3_refinement_gain_bits": catalogue["l3_refinement_gain_bits"],
        "conditional_g3_bits": None,
        "conditional_g3_status": validation["conditional_g3"],
        "conditional_log_enrichment_bits": validation["conditional_log_enrichment_bits"],
        "conditional_prefix_survival_difference": validation["conditional_prefix_survival_difference"],
        "negative_sampling": "exact legal uniform catalogue negatives",
        "entropy_bits": {"L1": catalogue["prefix_entropy_bits"][0],
                         "L2": catalogue["prefix_entropy_bits"][1],
                         "L3": catalogue["prefix_entropy_bits"][2]},
        "codebook_occupancy": catalogue["codebook_occupancy"],
        "codebook_perplexity_post_refit": [level["perplexity"] for level in levels],
        "codebook_keff_post_refit": [level["K_eff"] for level in levels],
        "codebook_o_pi_post_refit": [level["O_pi"] for level in levels],
        "codebook_sigma2_post_refit": [level["sigma2"] for level in levels],
        "codebook_keff_source": str(RESULT / "logs/training_metrics.jsonl") + " train_end.diagnostics",
        "stage2_dynamics": {
            "final_epoch": int(last_train["epoch"]),
            "final_collision": float(end["final_collision"]),
            "raw_unique": int(last_train.get("raw_unique", end.get("raw_unique", 0))),
            "infonce": None,
            "recon": float(last_train.get("recon", last_train.get("loss", 0.0))),
            "lr": None,
            "wall_time_s": float(end["total_wall_time_s"]),
            "checkpoint_selection": "final_epoch",
            "per_batch_optimizer_step": bool(start.get("per_batch_optimizer_step", False)),
            "steps_per_epoch": int(start.get("steps_per_epoch", 1)),
        },
        "sid_quality": None,
        "graph_target": None,
        "read_stage3_scores": False,
        "notes": ("issue835 manual record from the immutable run's item_sids.json + valid.parquet; "
                  "O_pi/K_eff/perplexity come from the post-refit residual K-Means diagnostics; "
                  "sigma2 is the per-level residual variance (paper's sigma2=Var(Z))"),
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
    }
    out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.read_text() != json.dumps(record, indent=2, ensure_ascii=False) + "\n":
        raise SystemExit(f"refusing to overwrite {out}")
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"record": str(out), "sha256": sha256(out),
                      "l3_collision": record["l3_collision"],
                      "l1_hard_er": record["l1_hard_er"],
                      "occupancy": record["codebook_occupancy"],
                      "keff": record["codebook_keff_post_refit"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
