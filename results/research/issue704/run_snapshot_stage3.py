#!/usr/bin/env python3
"""Issue #704: run the frozen 9956a50d Stage3 snapshot on the issue's SID.

The public worktree trainer differs from the frozen snapshot, so this launcher
imports the materialised snapshot directly, verifies both frozen hashes before
import, points CODE_PATH/LOG_PATH/SAVE_PATH at this run, and calls the trainer's
own main in single-GPU mode.  It changes no snapshot file and no training
constant.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "results/research/issue695/snapshot/stage3_T5Train"
TRAINER = SNAPSHOT / "train_HG-Rec.py"
BEAM = SNAPSHOT / "sid_beam_search.py"
TRAINER_SHA = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"
BEAM_SHA = "22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sid", required=True)
    parser.add_argument("--variant", default="TIGER_2018_guided_rq")
    args = parser.parse_args()
    sid = Path(args.sid).resolve()
    for path, expected in ((TRAINER, TRAINER_SHA), (BEAM, BEAM_SHA)):
        actual = _sha256(path)
        if actual != expected:
            raise SystemExit(f"frozen hash mismatch: {path} {actual} != {expected}")
    if not sid.is_file():
        raise SystemExit(f"SID missing: {sid}")

    os.environ["GENREC_SINGLE_GPU"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.pop("RANK", None)
    os.environ.pop("WORLD_SIZE", None)
    os.environ.pop("LOCAL_RANK", None)
    sys.path.insert(0, str(SNAPSHOT))
    spec = importlib.util.spec_from_file_location("genrec_stage3_issue704", str(TRAINER))
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load the frozen trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    result_root = REPO / "results/stage3_T5Train" / args.variant
    trainer.CODE_PATH = str(sid)
    trainer.RQVAE_VARIANT = args.variant
    trainer.LOG_PATH = str(result_root / "logs") + os.sep
    trainer.SAVE_PATH = str(result_root / "ckpt") + os.sep
    trainer.PER_USER_DUMP = True
    print(
        json.dumps(
            {
                "variant": args.variant,
                "sid": str(sid),
                "sid_sha256": _sha256(sid),
                "trainer": str(TRAINER),
                "trainer_sha256": _sha256(TRAINER),
                "beam": str(BEAM),
                "beam_sha256": _sha256(BEAM),
                "result_root": str(result_root),
            },
            indent=2,
        ),
        flush=True,
    )
    return int(trainer.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
