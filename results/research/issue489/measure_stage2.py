"""Build the issue #488 layered Stage2 record before Stage3.

The public `tools/issue252/layer_metrics.py` hardcodes the 2023 validation paths
and the 24,587-item catalogue.  This script calls the same metric functions with
the frozen 2018 split and writes the same SHA-keyed record schema.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphhier_rq"
sys.path.insert(0, str(TREE))

from tools.stage2_runtime.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from tools.stage2_runtime.run_workspace import load_run  # noqa: E402
from tools.stage2_runtime.archive_audit import sha256  # noqa: E402
import graphcoord as GC  # noqa: E402
import graphhier as GHI  # noqa: E402

ARM = "TIGER_2018_graphhier_rq"
RUN_ID = "stage2_e761ca0070414f8bab7f0418b5a53137"


def main() -> None:
    run = load_run(ROOT, RUN_ID, ARM)
    sid = Path(run["result"]) / "item_sids.json"
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    digest = hashlib.sha256(sid.read_bytes()).hexdigest()
    valid = ROOT / "results/stage0_build_parquet_2018/valid.parquet"
    train = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    validation = validation_metrics(rows, examples)
    baseline_sid = ROOT / "results/stage2_RQ-VAE/_runs/stage2_397339a04d674235a5abc8bdffe3caaa/TIGER_2018_graphcoord_rq/result/item_sids.json"
    base = json.loads(baseline_sid.read_text(encoding="utf-8"))
    changes = {}
    for level in (1, 2, 3):
        same = sum(tuple(payload[str(i)][:level]) == tuple(base[str(i)][:level])
                   for i in range(len(payload)))
        changes["l1" if level == 1 else "l1_l2" if level == 2 else "l1_l2_l3"] = 1.0 - same / len(payload)
    l1_head = json.loads((Path(run["result"]) / "graphhier_l1_head.json").read_text(encoding="utf-8"))
    l2_head = json.loads((Path(run["result"]) / "graphhier_l2_head.json").read_text(encoding="utf-8"))
    report = {
        "schema": "genrec.issue252.layer_metrics/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(sid.resolve()), "sha256": digest},
        "inputs": {
            "train": {"path": str(train), "sha256": sha256(train)},
            "valid": {"path": str(valid), "sha256": sha256(valid)},
        },
        "catalogue": catalogue_metrics(rows),
        "validation": validation,
        "encoding_changes_vs_r2_163": changes,
        "graph_target": {
            "path": "/".join(GC.TARGET_REL),
            "sha256": GC.TARGET_SHA256,
            "content_digest": GC.TARGET_DIGEST,
            "rule_id": GC.TARGET_RULE_ID,
        },
        "graph_audit": {
            "target_sha256": l1_head["target_sha256"],
            "target_digest": l1_head["target_digest"],
            "l1_coverage": l1_head["target_coverage"],
            "l2_coverage": l2_head["target_coverage"],
            "audit_loss_l1": l1_head["audit_loss"],
            "audit_loss_l2": l2_head["audit_loss"],
            "audit_swap_delta_l1": l1_head["audit_swap_delta"],
            "audit_swap_delta_l2": l2_head["audit_swap_delta"],
            "audit_rows": l1_head["audit_rows"],
        },
        "read_stage3_scores": False,
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
        "contract": {"path": "results/research/issue489/CONTRACT.md",
                     "sha256": sha256(ROOT / "results/research/issue489/CONTRACT.md")},
        "notes": "2018 valid split; catalogue_metrics and validation_metrics are the frozen public definitions",
    }
    output = ROOT / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(output), "sha256": sha256(output), "sid": digest,
                      "collision": report["catalogue"]["l3_collision"],
                      "occupancy": report["catalogue"]["codebook_occupancy"]}, indent=2))


if __name__ == "__main__":
    main()
