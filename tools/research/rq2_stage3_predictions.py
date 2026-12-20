#!/usr/bin/env python3
"""Diagnostic test-only Stage3 evaluation that saves per-sample predictions.

The formal Stage3 runs use the MCP count-only path.  For RQ2 we need the same
test-set predictions per sample; this wrapper loads each formal Stage3
checkpoint and runs only the official evaluate() path with COUNT_ONLY=0,
RECORD_DECODE_TRACE=False and SID_PREDICTION_DUMP=True.  It is not used as a
formal archive run; metrics are checked against the formal test_final.json.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage3_T5Train").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found")


REPO = repo_root()
OUT_ROOT_DEFAULT = REPO / "results" / "research" / "rq2_full_pipeline" / "stage3_predictions"


def child_run(variant: str, sid: str, ckpt: str, out_root: str) -> None:
    import importlib.util

    trainer_path = REPO / "stage3_T5Train" / "train_HG-Rec.py"
    if str(trainer_path.parent) not in sys.path:
        sys.path.insert(0, str(trainer_path.parent))
    spec = importlib.util.spec_from_file_location("rq2_stage3_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load Stage3 trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = sid
    trainer.RQVAE_VARIANT = variant
    trainer.LOG_PATH = os.path.join(out_root, variant, "logs") + os.sep
    trainer.SAVE_PATH = os.path.join(out_root, variant, "ckpt") + os.sep
    trainer.NUM_EPOCHS = 0
    trainer.TEST_ONLY_CKPT = ckpt
    trainer.COUNT_ONLY = False
    trainer.SID_PREDICTION_DUMP = True
    trainer.RECORD_DECODE_TRACE = False
    trainer.PER_USER_DUMP = False
    trainer.FAST = False
    trainer.COMPILE = False
    trainer.main()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=False)
    parser.add_argument("--sid", required=False)
    parser.add_argument("--ckpt", required=False)
    parser.add_argument("--out-root", default=str(OUT_ROOT_DEFAULT))
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        if not (args.variant and args.sid and args.ckpt):
            raise SystemExit("--child needs --variant --sid --ckpt")
        child_run(args.variant, args.sid, args.ckpt, args.out_root)
        return
    if not (args.variant and args.sid and args.ckpt):
        raise SystemExit("need --variant --sid --ckpt")
    out_root = Path(args.out_root)
    log_dir = out_root / args.variant
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "test_only_predictions.log"
    env = os.environ.copy()
    env["GENREC_COUNT_ONLY"] = "0"
    env["GENREC_DETERMINISTIC"] = "1"
    env["DETERMINISM_SEED"] = "42"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "42"
    env["GENREC_SINGLE_GPU"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.pop("WORLD_SIZE", None)
    env.pop("RANK", None)
    env.pop("LOCAL_RANK", None)
    determinism = REPO / "tools" / "mcp_shared" / "determinism"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(determinism), str(REPO), env.get("PYTHONPATH", "")]
    )
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--child",
        "--variant", args.variant, "--sid", args.sid, "--ckpt", args.ckpt,
        "--out-root", str(out_root),
    ]
    with log_path.open("wb") as sink:
        result = subprocess.run(cmd, stdout=sink, stderr=subprocess.STDOUT, env=env)
    print(f"exit={result.returncode} log={log_path}")
    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
