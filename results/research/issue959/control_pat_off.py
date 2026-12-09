"""Diagnostic control for issue #959: identical tree/recipe with PAT disabled."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE/reproduce/TIGER_2018_pat_rq"
REPO = TREE.parents[2]
sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results/research/issue959/control_no_pat"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 50
trainer.EVAL_INTERVAL = 5
trainer.NUM_WORKERS = 0
trainer.PAT_LAMBDA = 0.0

trainer.main()
rows = [json.loads(line) for line in
        trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
trend = [{"epoch": r["epoch"], "collision": r["collision"],
          "raw_unique": r["raw_unique"], "recon": r["recon"]}
         for r in rows if r.get("event") == "train" and "collision" in r]
print(json.dumps({"pat_lambda": trainer.PAT_LAMBDA, "trend": trend}, indent=1))
