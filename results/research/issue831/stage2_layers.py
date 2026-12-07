#!/usr/bin/env python3
"""Issue #831: manual layered SID record for the AdaSID v2 run (CLAUDE.md §63).

Mirrors the frozen definitions in tools/issue252/layer_metrics.py against the
2018 inputs; the codebook O_pi/K_eff at epoch 1000 is read from the trainer log
line (the diagnostics the run itself printed), not recomputed.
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

RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_d8f85ea3b4d24b98a6d562d53f5481a9/TIGER_2018_adasid_rq"
ARM = "TIGER_2018_adasid_rq"
RESULT = RUN / "result"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    sid = RESULT / "item_sids.json"
    payload = json.loads(sid.read_text())
    rows = np.asarray([payload[str(i)][:3] for i in range(int(payload and max(map(int, payload))) + 1)], dtype=np.int64)
    catalogue = catalogue_metrics(rows)
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    validation = validation_metrics(rows, examples)
    digest = sha256(sid)
    record = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN.parent.name,
        "sid": {"path": str(sid), "sha256": digest},
        "stage2_run_id": "stage2_d8f85ea3b4d24b98a6d562d53f5481a9",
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
        "codebook_keff_epoch1000": [41.467, 180.322, 154.61],
        "codebook_o_pi_epoch1000": [1 / 41.467, 1 / 180.322, 1 / 154.61],
        "codebook_keff_source": str(RESULT / "logs/train_migrated.log") + " epoch=1000 line",
        "stage2_dynamics": {
            "final_epoch": 1000,
            "final_collision": 0.04192703084055638,
            "raw_unique": 9506,
            "l_col_final": 0.0,
            "l_cf_final": 4.711,
            "tau_final": 1.0,
            "gate_mean_final": None,
            "lambda_col_final": 0.05,
            "lambda_cf_final": 0.25,
            "wall_time_s": 155.289,
            "checkpoint_selection": "final_epoch",
            "checkpoint_reload": "verified by smoke/entry n/a; see stage2_worker log",
        },
        "sid_quality": None,
        "graph_target": None,
        "read_stage3_scores": False,
        "notes": ("issue831 manual record from the immutable run's item_sids.json + valid.parquet; "
                  "O_pi = 1/K_eff from the run's epoch-1000 diagnostics; L_col^ada stayed 0 "
                  "(semantic gate) for all 1000 epochs"),
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
    }
    out = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.read_text() != json.dumps(record, indent=2, ensure_ascii=False) + "\n":
        raise SystemExit(f"refusing to overwrite {out}")
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"record": str(out), "sha256": sha256(out), "l3_collision": record["l3_collision"],
                      "l1_hard_er": record["l1_hard_er"], "occupancy": record["codebook_occupancy"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
