#!/usr/bin/env python3
"""Dump per-sample test predictions from an existing Stage4 checkpoint.

Diagnostic-only: skips training (NUM_EPOCHS=0), loads the existing checkpoint
via TEST_ONLY_CKPT, and runs the frozen Stage4 evaluation path with the SID
file bound to the arm. This is used to inspect per-sample coverage/strata and
is not archive evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _load_trainer():
    stage3_dir = ROOT / "stage3_T5Train"
    if str(stage3_dir) not in sys.path:
        sys.path.insert(0, str(stage3_dir))
    path = stage3_dir / "train_HG-Rec.py"
    spec = importlib.util.spec_from_file_location("genrec_stage3_diag_eval", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load Stage4 trainer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--sid", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sid = Path(args.sid)
    ckpt = Path(args.ckpt)
    if not sid.is_file():
        raise FileNotFoundError(sid)
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    for key, value in {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONHASHSEED": "42",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "GENREC_DETERMINISTIC": "1",
    }.items():
        os.environ[key] = value
    os.environ.pop("GENREC_COUNT_ONLY", None)
    os.environ.pop("GENREC_ALLOW_NONDETERMINISTIC", None)
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "GENREC_STAGE3_LAUNCHED"):
        os.environ.pop(key, None)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)

    trainer = _load_trainer()
    trainer.CODE_PATH = str(sid)
    trainer.RQVAE_VARIANT = args.label
    trainer.LOG_PATH = str(out / "logs") + os.sep
    trainer.SAVE_PATH = str(out / "ckpt") + os.sep
    trainer.NUM_EPOCHS = 0
    trainer.TEST_ONLY_CKPT = str(ckpt)
    trainer.SID_PREDICTION_DUMP = True
    trainer.PER_USER_DUMP = False
    trainer.RECORD_DECODE_TRACE = False
    trainer.NO_EVAL = True
    trainer.SKIP_TEST = False
    trainer.COUNT_ONLY = False

    trainer.main()

    logs = sorted((out / "logs" / "Amazon_2018_Instruments").glob("*/test_final.json"))
    if not logs:
        raise RuntimeError("test_final.json was not produced")
    run_dir = logs[-1].parent
    prediction = run_dir / "predictions" / "rank0.jsonl"
    summary = {
        "label": args.label,
        "sid": str(sid),
        "sid_sha256": hashlib.sha256(sid.read_bytes()).hexdigest(),
        "ckpt": str(ckpt),
        "ckpt_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "prediction_path": str(prediction),
        "test_final": str(run_dir / "test_final.json"),
    }
    (out / "diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
