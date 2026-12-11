"""Build the issue #534 layered Stage2 record before Stage3 (2018 catalogue)."""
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

ARM = "TIGER_2018_graphm3_gyroclean_rq"
RUN_ID = "stage2_84d5a5f6ceb24e1398a0fbad7109d3d7"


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
        same = sum(tuple(payload[str(i)][:level]) == tuple(base[str(i)][:level])
                   for i in range(len(payload)))
        key = {1: "l1", 2: "l1_l2", 3: "l1_l2_l3"}[level]
        changes[key] = 1.0 - same / len(payload)
    meta = json.loads((Path(run["result"]) / "graphcoord_head.json").read_text(encoding="utf-8"))
    report = {
        "schema": "genrec.issue252.layer_metrics/1",
        "arm": ARM,
        "run_id": RUN_ID,
        "sid": {"path": str(sid.resolve()), "sha256": digest},
        "inputs": {
            "train": {"path": str(train_path), "sha256": sha256(train_path)},
            "valid": {"path": str(valid_path), "sha256": sha256(valid_path)},
        },
        "catalogue": catalogue_metrics(rows),
        "validation": validation,
        "encoding_changes_vs_r2_163": changes,
        "graph_target": {
            "schema": "genrec.curvature_gain.target_identity/1",
            "path": "results/research/issue488/motif_tri_coords.npz",
            "sha256": meta["target_sha256"],
            "content_digest": meta["target_digest"],
            "rule_id": "curvature_gain.triangle_motif_spectral.v1",
            "coverage": meta["target_coverage"],
        },
        "readout": {
            "head": meta["head"],
            "head_sha256": meta["head_sha256"],
            "curvatures": meta["curvatures"],
            "tau": meta["tau"],
            "audit_loss": meta["audit_loss"],
            "audit_swap_delta": meta["audit_swap_delta"],
            "radius_mean": meta["radius_mean"],
            "radius_max": meta["radius_max"],
            "angle_mean": meta["angle_mean"],
            "angle_max": meta["angle_max"],
        },
    }
    out = ROOT / "results/research/issue534/stage2_metrics" / f"{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "sid_sha256": digest,
                      "catalogue": report["catalogue"],
                      "validation": validation}, indent=2))


if __name__ == "__main__":
    main()
