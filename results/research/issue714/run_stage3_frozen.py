"""Issue #714: run the fixed 9956a50d Stage3 trainer on the DRQ SID.

The snapshot is the already-materialised, read-only 9956a50d tree used by
issue #695.  Both the trainer and the vectorised beam module are hash-checked
before import.  Only CODE_PATH / variant / log and checkpoint paths are bound;
the frozen trainer source is not modified.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "results/research/issue695/snapshot/stage3_T5Train"
TRAINER = SNAPSHOT / "train_HG-Rec.py"
BEAM = SNAPSHOT / "sid_beam_search.py"
TRAINER_SHA = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"
BEAM_SHA = "22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6"
VARIANT = "TIGER_2018_drqk_rq"
SID = REPO / ("results/stage2_RQ-VAE/_runs/stage2_2b076ac083b941cb9c31e6a1a3baa3fa/"
              "TIGER_2018_drqk_rq/result/item_sids.json")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if sha(TRAINER) != TRAINER_SHA:
        raise SystemExit("frozen trainer hash mismatch: " + sha(TRAINER))
    if sha(BEAM) != BEAM_SHA:
        raise SystemExit("frozen beam hash mismatch: " + sha(BEAM))
    if not SID.is_file():
        raise SystemExit("SID missing: " + str(SID))
    if str(SNAPSHOT) not in sys.path:
        sys.path.insert(0, str(SNAPSHOT))
    spec = importlib.util.spec_from_file_location("genrec_stage3_9956a50d", str(TRAINER))
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load frozen trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = str(SID)
    trainer.RQVAE_VARIANT = VARIANT
    trainer.LOG_PATH = str(REPO / "results/stage3_T5Train" / VARIANT / "logs") + os.sep
    trainer.SAVE_PATH = str(REPO / "results/stage3_T5Train" / VARIANT / "ckpt") + os.sep
    trainer.PER_USER_DUMP = True
    trainer.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
