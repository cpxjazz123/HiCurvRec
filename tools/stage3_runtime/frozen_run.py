"""Issue #424: the frozen Stage3 execution entry for the QuaSID arm.

The formal Stage3 run must execute the exact trainer from commit
06223995cf812874905126f63330a48afaa2933d (sha256 a0780aa6...) while later
pushes to the public worktree stay unable to change the running source:
the whole stage3_T5Train tree is materialised once into
results/research/issue424/runs/<variant>/stage3_T5Train and every run
re-verifies the trainer hash before importing it.  The snapshot manifest
records the file hashes, the frozen commit/sha, the Stage2 SID/checkpoint
hashes and the frozen protocol constants for external verification.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FROZEN_COMMIT = "06223995cf812874905126f63330a48afaa2933d"
FROZEN_TRAINER_SHA256 = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"
VARIANT = os.environ.get("GENREC_FROZEN_VARIANT", "TIGER_2018_quasid2_rq")
STAGE2_RUN = os.environ.get("GENREC_FROZEN_STAGE2_RUN",
                           "stage2_05434c1ca9ed49dd9f4e5a178fce3a6f")
SID = Path(os.environ["GENREC_FROZEN_SID"]) if os.environ.get("GENREC_FROZEN_SID") else (
    REPO / "results/stage2_RQ-VAE/_runs" / STAGE2_RUN / VARIANT / "result/item_sids.json")
SNAPSHOT = REPO / "results/research/issue424/runs" / VARIANT
SNAPSHOT_STAGE3 = SNAPSHOT / "stage3_T5Train"
SNAPSHOT_TRAINER = SNAPSHOT_STAGE3 / "train_HG-Rec.py"
RESULT_ROOT = REPO / "results/stage3_T5Train"
MANIFEST = SNAPSHOT / "snapshot_manifest.json"

FROZEN_PROTOCOL = {
    "num_epochs": 150, "seed": 42, "beam_size": 20,
    "train_batch_per_process": 4096, "infer_batch_per_process": 512,
    "world_size": 1,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _materialise() -> None:
    if SNAPSHOT_TRAINER.is_file():
        if _sha256(SNAPSHOT_TRAINER) != FROZEN_TRAINER_SHA256:
            raise SystemExit(
                f"snapshot trainer hash mismatch: {_sha256(SNAPSHOT_TRAINER)}; "
                f"expected {FROZEN_TRAINER_SHA256}")
        return
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", FROZEN_COMMIT, "stage3_T5Train"],
        capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(SNAPSHOT)
    if not SNAPSHOT_TRAINER.is_file():
        raise SystemExit("the frozen commit does not contain stage3_T5Train/train_HG-Rec.py")
    # The frozen trainer derives the repo root from its own location; the dataset
    # and Stage2 artifacts live under the real repo results. The symlink keeps the
    # snapshot read-only while the run writes through the patched absolute paths.
    results_link = SNAPSHOT / "results"
    if not results_link.exists():
        results_link.symlink_to(REPO / "results")
    actual = _sha256(SNAPSHOT_TRAINER)
    if actual != FROZEN_TRAINER_SHA256:
        raise SystemExit(f"frozen trainer hash mismatch: {actual}")


def _write_manifest() -> None:
    files = {}
    for path in sorted(SNAPSHOT_STAGE3.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files[str(path.relative_to(SNAPSHOT))] = _sha256(path)
    export = json.loads((SID.parent / "export_manifest.json").read_text(encoding="utf-8"))
    checkpoint = Path(export["checkpoint"])
    checkpoint = checkpoint if checkpoint.is_absolute() else (REPO / checkpoint)
    manifest = {
        "variant": VARIANT,
        "frozen_commit": FROZEN_COMMIT,
        "frozen_trainer_sha256": FROZEN_TRAINER_SHA256,
        "trainer_sha256": _sha256(SNAPSHOT_TRAINER),
        "snapshot_root": str(SNAPSHOT),
        "files": files,
        "sid": str(SID),
        "sid_sha256": _sha256(SID),
        "stage2_checkpoint": str(checkpoint),
        "stage2_checkpoint_sha256": _sha256(checkpoint),
        "stage2_export_manifest": str(SID.parent / "export_manifest.json"),
        "stage2_export_manifest_sha256": _sha256(SID.parent / "export_manifest.json"),
        "protocol": FROZEN_PROTOCOL,
        "result_root": str(RESULT_ROOT),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _require_gate_receipt() -> None:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.stage3_runtime.sid_quality import verify_gate_receipt
    verdict = verify_gate_receipt(SID)
    if not verdict.get("allow"):
        raise SystemExit("frozen Stage4 launch blocked by SID gate: "
                         + str(verdict.get("reason")))


def _worker() -> int:
    _require_gate_receipt()
    if str(SNAPSHOT_STAGE3) not in sys.path:
        sys.path.insert(0, str(SNAPSHOT_STAGE3))
    import importlib.util
    if _sha256(SNAPSHOT_TRAINER) != FROZEN_TRAINER_SHA256:
        raise SystemExit("the snapshot trainer changed before import")
    spec = importlib.util.spec_from_file_location(
        "genrec_stage3_frozen", str(SNAPSHOT_TRAINER))
    if spec is None or spec.loader is None:
        raise SystemExit("could not load the frozen Stage3 trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = str(SID)
    trainer.RQVAE_VARIANT = VARIANT
    trainer.LOG_PATH = str(RESULT_ROOT / VARIANT / "logs") + os.sep
    trainer.SAVE_PATH = str(RESULT_ROOT / VARIANT / "ckpt") + os.sep
    trainer.PER_USER_DUMP = True
    trainer.main()
    return 0


def main() -> int:
    global VARIANT, STAGE2_RUN, SID, SNAPSHOT, SNAPSHOT_STAGE3, SNAPSHOT_TRAINER, MANIFEST
    if "--worker" in sys.argv:
        return _worker()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--stage2-run", default=STAGE2_RUN)
    parser.add_argument("--sid", default="")
    args = parser.parse_args()
    VARIANT = args.variant
    STAGE2_RUN = args.stage2_run
    SID = Path(args.sid) if args.sid else (
        REPO / "results/stage2_RQ-VAE/_runs" / STAGE2_RUN / VARIANT / "result/item_sids.json")
    SNAPSHOT = REPO / "results/research/issue424/runs" / VARIANT
    SNAPSHOT_STAGE3 = SNAPSHOT / "stage3_T5Train"
    SNAPSHOT_TRAINER = SNAPSHOT_STAGE3 / "train_HG-Rec.py"
    MANIFEST = SNAPSHOT / "snapshot_manifest.json"
    os.environ["GENREC_FROZEN_VARIANT"] = VARIANT
    os.environ["GENREC_FROZEN_STAGE2_RUN"] = STAGE2_RUN
    os.environ["GENREC_FROZEN_SID"] = str(SID)
    _require_gate_receipt()
    _materialise()
    _write_manifest()
    env = os.environ.copy()
    env["GENREC_SINGLE_GPU"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["WORLD_SIZE"] = "1"
    return subprocess.call([sys.executable, str(Path(__file__).resolve()), "--worker"],
                           env=env, cwd=str(REPO))


if __name__ == "__main__":
    raise SystemExit(main())
