"""Build the issue #485 layered Stage2 record before Stage3.

The public `tools/issue252/layer_metrics.py` still hardcodes the 2023 validation
paths and the 24,587-item catalogue.  This issue's frozen catalogue is 2018
(9,922 items), so this script calls the same metric functions with the 2018
valid split and writes the same SHA-keyed record schema.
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

from tools.stage2_runtime.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from tools.stage2_runtime.run_workspace import load_run  # noqa: E402
from tools.stage2_runtime.archive_audit import sha256  # noqa: E402

ARM = "TIGER_2018_graphsq_rq"
RUN_ID = "stage2_issue485_r1"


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
        same = sum(tuple(payload[str(i)][:level]) == tuple(base[str(i)][:level]) for i in range(len(payload)))
        changes["l1" if level == 1 else "l1_l2" if level == 2 else "l1_l2_l3"] = 1.0 - same / len(payload)
    sq_meta = json.loads((Path(run["result"]) / "sq_head.json").read_text(encoding="utf-8"))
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
            "path": "results/research/issue378/graph_coords.npz",
            "sha256": "a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef",
            "content_digest": "3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c",
            "rule_id": "curvature_gain.graph_diffusion.v1",
        },
        "sq_audit": {
            "target_sha256": sq_meta["target_sha256"],
            "audit_loss": sq_meta["audit_loss"],
            "audit_swap_delta": sq_meta["audit_swap_delta"],
            "valid_rows": sq_meta["valid_rows"],
        },
        "read_stage3_scores": False,
        "evaluator": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
        "contract": {"path": "results/research/issue485/CONTRACT.md",
                     "sha256": sha256(ROOT / "results/research/issue485/CONTRACT.md")},
        "notes": "2018 valid split; catalogue_metrics and validation_metrics are the frozen public definitions",
    }
    output = ROOT / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(output), "sha256": sha256(output),
                      "collision": report["catalogue"]["l3_collision"],
                      "l1_hard_er": validation["l1_hard_er"],
                      "changes": changes,
                      "sq_audit_loss": sq_meta["audit_loss"]}, indent=2))


if __name__ == "__main__":
    main()
