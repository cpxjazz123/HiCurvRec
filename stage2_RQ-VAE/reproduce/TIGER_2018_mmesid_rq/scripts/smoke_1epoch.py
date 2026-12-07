"""Internal 1-epoch smoke for issue #798; never a formal Stage2 launch.

Runs the real trainer ``main`` once, with the frozen config except EPOCHS=1,
and writes under ``results/research/issue798/smoke`` so the formal Stage2
result directory is not touched.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results" / "research" / "issue798" / "smoke"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 1
trainer.WARMUP_EPOCHS = 0
trainer.EVAL_INTERVAL = 1
trainer.NUM_WORKERS = 0

if __name__ == "__main__":
    trainer.main()
