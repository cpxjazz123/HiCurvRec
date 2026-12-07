"""Issue #842: run the real GAOQ entry for one epoch into an issue workspace."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq"
OUT = REPO / "results/research/issue842/run"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["GENREC_SINGLE_GPU"] = "1"
sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402

trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "logs" / "training_metrics.jsonl"
trainer.EPOCHS = 1
trainer.EVAL_INTERVAL = 1

if __name__ == "__main__":
    trainer.main()
    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    end = next(row for row in rows if row.get("event") == "train_end")
    print(json.dumps({key: end[key] for key in
                      ("final_collision", "sid_shape", "unique_after_extend")},
                     indent=1))
