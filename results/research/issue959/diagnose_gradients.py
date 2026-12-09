"""Issue #959: per-epoch PAT gradient share on the real training path."""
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

OUT = REPO / "results/research/issue959/diag_grad"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 12
trainer.EVAL_INTERVAL = 1
trainer.NUM_WORKERS = 0

AUDIT: dict = {"batches": []}
original = trainer.train_epoch


def wrapped(*args, **kwargs):
    kwargs["audit"] = AUDIT
    kwargs["audit_batches"] = 3
    return original(*args, **kwargs)


trainer.train_epoch = wrapped
trainer.main()
per_epoch = []
for epoch in range(12):
    rows = [b for b in AUDIT["batches"] if b["step"] // 3 == epoch][:3]
    if not rows:
        continue
    share = {k: sum(r["grad_norm_share"][k] for r in rows) / len(rows)
             for k in ("reconstruction", "quantization", "pat_pop")}
    loss = {k: sum(r["losses"][k] for r in rows) / len(rows)
            for k in ("reconstruction", "quantization", "pat_pop")}
    per_epoch.append({"epoch": epoch + 1, "grad_share": share, "loss": loss})
print(json.dumps(per_epoch, indent=1))
(OUT.parent / "diag_grad.json").write_text(json.dumps(per_epoch, indent=1) + "\n")
