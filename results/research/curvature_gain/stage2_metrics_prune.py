"""Issue #378 layered SID metrics (CLAUDE.md §63), reusing the frozen evaluator."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphprune_rq"
RUN_ID = "stage2_4b434678bd164c39bfbfa671cfd35b24"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "stage2_RQ-VAE" / "TIGER_2018_graphprune_rq"))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from graphcoord import GraphTarget  # noqa: E402
from tools.stage2.target_identity import check_metrics_payload  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_existing_record(output: Path, target: GraphTarget) -> None:
    """Validate a historical record against the declared target before any write."""
    if output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
        check_metrics_payload(payload, target.identity(), REPO)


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

    level_unique, level_max = [], []
    for level in range(3):
        counts = np.bincount(rows[:, level], minlength=256)
        level_unique.append(int((counts > 0).sum()))
        level_max.append(int(counts.max()))
    target = GraphTarget()
    check_existing_record(output, target)

    report = {
        "schema": "genrec.issue402.stage2_metrics/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(SID), "sha256": digest},
        "inputs": {
            "train": {"path": str(train), "sha256": sha256(train)},
            "valid": {"path": str(valid), "sha256": sha256(valid)},
        },
        "catalogue": catalogue,
        "validation": validation,
        "headline": {
            "l1_hard_er": validation["l1_hard_er"],
            "l1_positive_hit_rate": validation["l1_positive_hit_rate"],
            "l1_negative_hit_probability": validation["l1_negative_hit_probability"],
            "distinct_l2_prefixes": catalogue["distinct_l2_prefixes"],
            "distinct_l3_triples": catalogue["distinct_l3_triples"],
            "l3_collision": catalogue["l3_collision"],
            "l3_refinement_gain_bits": catalogue["l3_refinement_gain_bits"],
            "conditional_g3": "MISSING (frozen layer-metrics contract; not invented)",
            "codebook_occupancy": catalogue["codebook_occupancy"],
        },
        "graph_target": target.identity(),
        "levels": {
            "unique": level_unique,
            "max_bucket": level_max,
        },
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
    print(json.dumps({"headline": report["headline"], "levels": report["levels"],
                      "graph_target": report["graph_target"]}, indent=1))
    print("record", output)


if __name__ == "__main__":
    main()
