"""Issue #961 diagnostic: freeze the transform at a=b=1 to isolate adaptation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE/reproduce/TIGER_2018_card_rq"
REPO = TREE.parents[2]
sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results/research/issue961/diag_frozen"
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

Original = trainer.RQVAE


def frozen_factory(*args, **kwargs):
    model = Original(*args, **kwargs)
    with torch.no_grad():
        model.nvq.a_raw.fill_(0.5413248)  # softplus(x) = 1
        model.nvq.b_raw.fill_(0.5413248)
    model.nvq.a_raw.requires_grad_(False)
    model.nvq.b_raw.requires_grad_(False)
    return model


trainer.RQVAE = frozen_factory
trainer.main()
rows = [json.loads(line) for line in
        trainer.METRICS_PATH.read_text().splitlines() if line.strip()]
trend = [{"epoch": r["epoch"], "collision": r["collision"],
          "raw_unique": r["raw_unique"], "quant": r.get("quant")}
         for r in rows if r.get("event") == "train" and "collision" in r]
print(json.dumps(trend, indent=1))
