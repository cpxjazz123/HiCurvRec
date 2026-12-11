"""Issue #719: one frozen-recip baseline calibration run.

Usage: python3.9 results/research/issue719/run_baseline.py r1

Creates an immutable _runs workspace around the frozen baseline tree, runs the
existing launcher, and leaves item_sids.json / rqvae_best.pth for Stage3.
No candidate source or target is modified.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.stage2_runtime.archive_audit import source_hashes  # noqa: E402
from tools.research.stage2 import launcher  # noqa: E402

BASELINE = REPO / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"
ARM = "TIGER_2018_graphrecip_rq"
TARGET = REPO / "results/research/issue500/motif_recip_coords.npz"
TARGET_SHA = "ece35a2f67dab9b56005da86dcfcca55fd4bc8b567237f4b47d3092b1ca288f5"
R2_KEY = "206"

ENTRY = '''"""Generated issue #719 calibration adapter for one frozen baseline run."""
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parent
REPO = next(p for p in SOURCE.parents
            if (p / "tools/research/stage2/contract.py").is_file())
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if sys.path[0] != str(SOURCE):
    sys.path.insert(0, str(SOURCE))
from tools.stage2_runtime.run_workspace import load_run
from tools.research.stage2 import launcher

run = load_run(REPO, {run_id!r}, {arm!r})
RESULT = Path(run["result"])
if __name__ == "__main__":
    if not launcher.is_child_rank():
        raise SystemExit(launcher.launch(Path(__file__), RESULT, python=sys.executable))
    import train_rqvae as t
    t.RUN_ID = run["run_id"]
    t.RESULT_DIR = RESULT
    t.LOG_DIR = RESULT / "logs"
    t.METRICS_PATH = t.LOG_DIR / "training_metrics.jsonl"
    t.OUTPUT_SID = RESULT / "sids_for_hgrec.npy"
    t.OUTPUT_JSON = RESULT / "item_sids.json"
    t.CHECKPOINT = RESULT / "rqvae_best.pth"
    t.main()
'''


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_baseline() -> dict:
    ledger = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())
    files = ledger[R2_KEY]["files"]
    prefix = ARM + "/"
    critical = ["graphcoord.py", "graphrecip.py", "graphcoord_reference.py",
                "train_rqvae.py", "model/__init__.py", "model/layers.py",
                "model/model.py", "model/utils.py"]
    mismatches = {}
    for name in critical:
        key = prefix + name
        current = sha(BASELINE / name)
        if files.get(key) != current:
            mismatches[name] = {"current": current, "r2_206": files.get(key)}
    if mismatches:
        raise SystemExit("critical baseline hash mismatch: " + json.dumps(mismatches, indent=2))
    if sha(TARGET) != TARGET_SHA:
        raise SystemExit("recip target hash mismatch")
    return {"critical": {name: sha(BASELINE / name) for name in critical},
            "target_sha256": TARGET_SHA,
            "test_graphrecip_r2_206": files.get(prefix + "tests/test_graphrecip.py"),
            "test_graphrecip_current": sha(BASELINE / "tests/test_graphrecip.py")}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"r1", "r2", "r3", "r3b"}:
        raise SystemExit("usage: run_baseline.py r1|r2|r3")
    label = sys.argv[1]
    verified = verify_baseline()
    run_id = "issue719_baseline_" + label
    arm = ARM
    base = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm
    src, result = base / "src", base / "result"
    if base.exists():
        raise SystemExit("run workspace already exists: " + str(base))
    src.mkdir(parents=True)
    result.mkdir()
    for path in sorted(BASELINE.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(BASELINE)
        destination = src / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    entry = src / "execution_entry.py"
    entry.write_text(ENTRY.format(run_id=run_id, arm=arm), encoding="utf-8")
    logs = {"run_log": str(result / "logs/train_run.log"),
            "native_log": str(result / "logs/train_migrated.log"),
            "metrics": str(result / "logs/training_metrics.jsonl")}
    workspace = {
        "schema": "genrec.stage2.run_workspace/1",
        "run_id": run_id, "arm": arm,
        "source": str(src), "result": str(result),
        "entry": str(entry), "workspace": str(base / "workspace.json"),
        "logs": logs,
        "admitted_tree": str(BASELINE),
        "admitted_sources": source_hashes(BASELINE),
        "snapshot_sources": source_hashes(src),
        "issue": 719,
        "label": label,
        "baseline_verification": verified,
    }
    (base / "workspace.json").write_text(json.dumps(workspace, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"run_id": run_id, "workspace": str(base / "workspace.json"),
                      "critical_hashes": verified["critical"],
                      "target_sha256": verified["target_sha256"]}, indent=2))
    rc = launcher.launch(entry, result, python=sys.executable)
    print(json.dumps({"run_id": run_id, "exit_code": rc,
                      "result": str(result),
                      "sid_sha256": sha(result / "item_sids.json") if (result / "item_sids.json").is_file() else None,
                      "checkpoint_sha256": sha(result / "rqvae_best.pth") if (result / "rqvae_best.pth").is_file() else None},
                     indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
