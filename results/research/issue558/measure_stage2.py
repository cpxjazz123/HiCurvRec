"""Build the issue #550 layered Stage2 record before Stage3."""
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

ARM = "TIGER_2018_graphwedge_isogeoalign_rq"
RUN_ID = "stage2_5199592fe6694d4c87067f6f295aed34"
TARGET_PATH = "results/research/issue558/motif_wedge_isogeoalign_coords.npz"
TARGET_SHA256 = "287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57"
TARGET_DIGEST = "95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868"
TARGET_RULE_ID = "genrec.issue558.motif_wedge_isogeoalign/1"


def main() -> None:
    run = load_run(ROOT, RUN_ID, ARM)
    sid = Path(run["result"]) / "item_sids.json"
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    digest = hashlib.sha256(sid.read_bytes()).hexdigest()
    valid_path = ROOT / "results/stage0_build_parquet_2018/valid.parquet"
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid_path, columns=["history", "seen_history", "target"]).to_pylist()
    validation = validation_metrics(rows, examples)
    baseline_sid = ROOT / "results/stage2_RQ-VAE/_runs/stage2_397339a04d674235a5abc8bdffe3caaa/TIGER_2018_graphcoord_rq/result/item_sids.json"
    base = json.loads(baseline_sid.read_text(encoding="utf-8"))
    changes = {}
    for level in (1, 2, 3):
        same = sum(tuple(payload[str(i)][:level]) == tuple(base[str(i)][:level]) for i in range(len(payload)))
        key = {1: "l1", 2: "l1_l2", 3: "l1_l2_l3"}[level]
        changes[key] = 1.0 - same / len(payload)
    meta = json.loads((Path(run["result"]) / "graphcoord_head.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "results/research/issue558/isogeoalign_stats.json").read_text())
    report = {
        "schema": "genrec.issue252.layer_metrics/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(sid.resolve()), "sha256": digest},
        "inputs": {"train": {"path": str(train_path), "sha256": sha256(train_path)},
                   "valid": {"path": str(valid_path), "sha256": sha256(valid_path)}},
        "catalogue": catalogue_metrics(rows),
        "validation": validation,
        "encoding_changes_vs_r2_163": changes,
        "graph_target": {"schema": TARGET_RULE_ID, "rule_id": TARGET_RULE_ID,
                         "path": TARGET_PATH, "sha256": TARGET_SHA256,
                         "content_digest": TARGET_DIGEST, "coverage": meta["target_coverage"]},
        "readout": {"head": meta["head"], "head_sha256": meta["head_sha256"],
                    "audit_loss": meta["audit_loss"], "audit_swap_delta": meta["audit_swap_delta"]},
        "curvature_embedding": {
            "curvatures": stats["curvatures"],
            "max_curvature": max(abs(v) for v in stats["curvatures"]),
            "block_scales": stats["block_scales"],
            "sd_scalar": stats["sd_scalar"],
            "gate": stats["audit"]["gate"],
            "heldout": stats["audit"]["audits"],
        },
    }
    out = ROOT / "results/research/issue558/stage2_metrics" / f"{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "sid_sha256": digest,
                      "catalogue": report["catalogue"], "validation": validation,
                      "encoding_changes_vs_r2_163": changes}, indent=2))


if __name__ == "__main__":
    main()
