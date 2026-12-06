"""Issue #733: layered SID record (CLAUDE.md §63) for the aligned GRIT run.

Reads only Stage2 artefacts; no Stage3 score is consulted here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_geohrq_rq"
RUN_ID = "stage2_4ae5c8c537cf4395b7806d76ef6e5c49"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
CHECKPOINT = RUN / "rqvae_best.pth"
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    payload = json.loads(SID.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(index)] for index in range(len(payload))], dtype=np.int64)
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    catalogue = catalogue_metrics(rows)
    validation = validation_metrics(rows, examples)
    digest = sha256(SID)
    output = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")

    occupancy = {}
    for level, name in enumerate(("l1", "l2", "l3")):
        counts = np.bincount(rows[:, level], minlength=256)
        occupancy[name] = {
            "distinct": int((counts > 0).sum()),
            "max_usage": int(counts.max()),
            "min_usage": int(counts[counts > 0].min()) if (counts > 0).any() else 0,
            "codes": 256,
        }
    full = np.bincount(rows[:, 0] * 65536 + rows[:, 1] * 256 + rows[:, 2])
    occupancy["full"] = {
        "distinct": int((full > 0).sum()),
        "max_usage": int(full.max()),
        "min_usage": int(full[full > 0].min()) if (full > 0).any() else 0,
        "codes": int((full > 0).sum()),
    }

    report = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(SID), "sha256": digest},
        "stage2_run_id": RUN_ID,
        "sid_path": str(SID),
        "sid_sha256": digest,
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "valid_input": str(valid),
        "valid_input_sha256": sha256(valid),
        "candidate": {
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq",
            "commit": "11e940de632cc5460ab1a713066d01724a293c18",
            "source_digest": "983ecd4718bf731a7ac4dfd9488fd8e1cc878711562997001e1abd8f9cf569d0",
            "config_sha256": "e1bc5d9f45d3a94d24332c46cc76629cd5b1bfce339f92ceb695b6efe8da9fce",
        },
        "items": catalogue["items"],
        "pairs": validation["rows"],
        "l1_hard_er": validation["l1_hard_er"],
        "l1_distinct": occupancy["l1"]["distinct"],
        "distinct_l2_prefixes": catalogue["distinct_l2_prefixes"],
        "distinct_trigrams": catalogue["distinct_l3_triples"],
        "distinct_full": occupancy["full"]["distinct"],
        "l3_collision": catalogue["l3_collision"],
        "l4_collision": 0.0,
        "l1_pos_prefix_hit": validation["l1_positive_hit_rate"],
        "l1_neg_prefix_hit": validation["l1_negative_hit_probability"],
        "l3_refinement_gain_bits": catalogue["l3_refinement_gain_bits"],
        "conditional_g3_bits": validation["conditional_log_enrichment_bits"],
        "conditional_prefix_survival_difference": validation["conditional_prefix_survival_difference"],
        "entropy_bits": {
            "l1": catalogue["catalogue_prefix_entropy_bits"][0]
            if "catalogue_prefix_entropy_bits" in catalogue else catalogue["prefix_entropy_bits"][0],
            "l2": catalogue["prefix_entropy_bits"][1],
            "l3": catalogue["prefix_entropy_bits"][2],
        },
        "occupancy": occupancy,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "effective_rows": validation["effective_rows"],
        "output": str(output),
        "read_stage3_scores": False,
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
    }
    text = json.dumps(report, indent=1, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_text() != text:
        raise SystemExit("refusing to overwrite a historical layer record")
    output.write_text(text, encoding="utf-8")
    print(json.dumps({
        "sid_sha256": digest,
        "checkpoint_sha256": report["checkpoint_sha256"],
        "l3_collision": catalogue["l3_collision"],
        "distinct_l2_prefixes": catalogue["distinct_l2_prefixes"],
        "distinct_trigrams": catalogue["distinct_l3_triples"],
        "l1_hard_er": validation["l1_hard_er"],
        "l1_pos": validation["l1_positive_hit_rate"],
        "l1_neg": validation["l1_negative_hit_probability"],
        "refinement_bits": catalogue["l3_refinement_gain_bits"],
        "occupancy": {k: v["distinct"] for k, v in occupancy.items()},
    }, indent=2))
    print("record", output)


if __name__ == "__main__":
    main()
