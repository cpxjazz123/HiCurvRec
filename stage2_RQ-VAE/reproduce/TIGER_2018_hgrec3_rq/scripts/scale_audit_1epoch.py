"""Issue #854 1-epoch scale audit for HG-Rec; no formal Stage2 is started.

Runs the real ``train_rqvae.main`` for one epoch with per-batch updates and the
paper's Instruments parameters, then records the reconstruction, commitment and
codebook terms' losses and gradient shares on encoder/rq/decoder.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results" / "research" / "issue854" / "run"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 1
trainer.EVAL_INTERVAL = 1
trainer.NUM_WORKERS = 0


def main() -> None:
    audit: dict = {"batches": []}
    trainer.main(scale_audit=audit)

    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    details = next(row for row in rows if row.get("event") == "train_start_details")
    epoch_row = [row for row in rows if row.get("event") == "train" and row.get("epoch") == 1][-1]
    eval_row = [row for row in rows if row.get("event") == "eval" and row.get("epoch") == 1][-1]
    batches = audit["batches"]
    if not batches:
        raise RuntimeError("scale audit captured no batches")
    losses = {
        "reconstruction": float(epoch_row["recon"]),
        "quantization": float(epoch_row["quantization"]),
        "commitment": float(epoch_row["commitment"]),
        "codebook": float(epoch_row["codebook"]),
        "total": float(epoch_row["loss"]),
    }
    shares = {name: float(np.mean([b["grad_norm_share"][name] for b in batches]))
              for name in trainer.AUDIT_TERMS}
    norms = {name: float(np.mean([b["grad_norm"][name] for b in batches]))
             for name in trainer.AUDIT_TERMS}
    payload = {
        "epochs": 1,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "optimizer": trainer.OPTIMIZER,
        "weight_decay": trainer.WEIGHT_DECAY,
        "gradient_clip": trainer.GRADIENT_CLIP_NORM,
        "beta": trainer.BETA,
        "curvature": 1.0,
        "codebook_size": list(trainer.CODEBOOK_SIZE),
        "per_batch_optimizer_step": bool(details.get("per_batch_optimizer_step")),
        "scheduler": details.get("scheduler"),
        "scheduler_step": details.get("scheduler_step"),
        "steps_per_epoch": int(details.get("steps_per_epoch", 0)),
        "losses": losses,
        "raw_auxiliary": {"quantization": losses["quantization"],
                          "commitment": losses["commitment"],
                          "codebook": losses["codebook"]},
        "grad_norm_share": shares,
        "grad_norm_mean": norms,
        "grad_norm_total_mean": float(np.mean([b["grad_norm_total"] for b in batches])),
        "grad_norm_scope": "encoder.rq.decoder",
        "weights": {"reconstruction": 1.0, "codebook": 1.0,
                    "commitment": trainer.BETA},
        "audit_batches": len(batches),
        "collision_after_1_epoch": float(eval_row["collision"]),
        "raw_unique_after_1_epoch": int(eval_row["raw_unique"]),
        "level_unique_after_1_epoch": eval_row.get("level_unique"),
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = OUT.parent / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
