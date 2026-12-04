"""Build the Issue #564 Stage2 record before Stage3 (2018 frozen catalogue)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
target_identity_rel = "results/research/issue579/graphwedge_target_identity.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from tools.research.stage2.sid_quality import evaluate  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover(arm: str) -> tuple[Path, Path, str]:
    runs = ROOT / "results/stage2_RQ-VAE/_runs"
    candidates = sorted(runs.glob(f"*/{arm}/result/item_sids.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    direct = ROOT / "results/stage2_RQ-VAE" / arm / "item_sids.json"
    if direct.is_file():
        candidates.insert(0, direct)
    if not candidates:
        raise FileNotFoundError("no item_sids.json for " + arm)
    sid = candidates[0]
    result = sid.parent
    run_id = sid.parents[2].name if sid.parents[2].name.startswith("stage2_") else result.parent.name
    return sid, result, run_id


def main() -> None:
    arm = "TIGER_2018_graphwedge_isocurvassign_rq"
    sid, result, run_id = discover(arm)
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    digest = sha(sid)
    valid_path = ROOT / "results/stage0_build_parquet_2018/valid.parquet"
    train_path = ROOT / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid_path, columns=["history", "seen_history", "target"]).to_pylist()
    quality = evaluate(sid)
    identity = json.loads((ROOT / target_identity_rel).read_text())
    report = {
        "schema": "genrec.issue599.stage2_record/1",
        "arm": arm,
        "run_id": run_id,
        "sid": {"path": str(sid.resolve()), "sha256": digest},
        "sid_path": str(sid.resolve()),
        "sid_sha256": digest,
        "graph_target": {
            "schema": identity.get("schema", "genrec.curvature_gain.target_identity/1"),
            "path": identity["target_path"],
            "sha256": identity["target_sha256"],
            "content_digest": identity["target_digest"],
            "rule_id": identity["rule_id"],
        },
        "inputs": {
            "train": {"path": str(train_path), "sha256": sha(train_path)},
            "valid": {"path": str(valid_path), "sha256": sha(valid_path)},
        },
        "catalogue": catalogue_metrics(rows),
        "validation": validation_metrics(rows, examples),
        "sid_quality": quality,
        "calibration": identity,
        "codebook": (json.loads((ROOT / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result/graphcoord_head.json").read_text())),
        "read_stage3_scores": False,
        "notes": "2018 catalogue; collision/quant_error/effective_rank are the gate's own definitions",
    }
    output = ROOT / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / (digest + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(output), "sha256": sha(output),
                      "sid_sha256": digest, "allow": quality["allow"],
                      "collision": quality["collision"],
                      "quant_error": quality["quant_error"],
                      "effective_rank": quality["effective_rank"],
                      "l1_hard_er": report["validation"]["l1_hard_er"]}, indent=2))


if __name__ == "__main__":
    main()
