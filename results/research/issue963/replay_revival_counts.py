"""Issue #963 diagnostic: count dead-code revivals by replaying the locked run.

The locked source did not log the per-step revival count. This replay imports the
exact source snapshot, monkeypatches only the counting wrapper, and reruns the
same 1000-epoch recipe; it is not a second experimental record.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / ("results/stage2_RQ-VAE/_runs/"
              "stage2_db3d2e910f02422bb0d41fea8a84ae9c/TIGER_2018_card_rq/src")
OUT = REPO / "results/research/issue963/revival_replay"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"

COUNTS = {"calls": 0, "revived": 0, "steps_with_revival": 0, "max_per_call": 0}
original = RQVAE.restart_dead_codes


def counted(self, embeddings):
    n = original(self, embeddings)
    COUNTS["calls"] += 1
    COUNTS["revived"] += int(n)
    COUNTS["steps_with_revival"] += int(n > 0)
    COUNTS["max_per_call"] = max(COUNTS["max_per_call"], int(n))
    return n


RQVAE.restart_dead_codes = counted
trainer.main()
result = {"epochs": trainer.EPOCHS, "steps_per_epoch": 3, **COUNTS,
          "replay_only": True,
          "note": "instrumentation replay of the locked source; not a second experimental run"}
(REPO / "results/research/issue963/revival_counts.json").write_text(
    json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=1))
