"""One-epoch four-rank smoke for the issue #386 candidate (diagnostic only)."""
from __future__ import annotations

import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE" / "TIGER_2018_graphmargin_rq"
sys.path.insert(0, str(TREE))
import train_rqvae as t  # noqa: E402

OUT = Path(__file__).resolve().parent / "ddp_smoke_margin"
t.EPOCHS = 1
t.RAMP_START_EPOCH = 0
t.EVAL_INTERVAL = 1
t.RESULT_DIR = OUT
t.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
t.OUTPUT_JSON = OUT / "item_sids.json"
t.CHECKPOINT = OUT / "rqvae_best.pth"
t.LOG_DIR = OUT / "logs"
t.METRICS_PATH = t.LOG_DIR / "training_metrics.jsonl"
t.main()
