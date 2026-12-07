"""Issue #824 1-epoch scale audit for LETTER; no formal Stage2 is started.

Runs the real ``train_rqvae.main`` for one epoch with the official RQ-VAE
coupling (batch 1024, LR 1e-3 constant, per-batch updates, alpha=0.01,
beta=0.0001) and records epoch-averaged losses plus the weighted terms'
gradient norms on encoder/rq/decoder for the first audit batches.

Usage: ``python3.9 scripts/scale_audit_1epoch.py``.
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

import letter2  # noqa: E402
import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results" / "research" / "issue824" / "run"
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


def main() -> None:
    audit: dict = {"batches": []}
    trainer.main(scale_audit=audit)

    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    epoch_row = [row for row in rows
                 if row.get("event") == "train" and row.get("epoch") == 1][-1]
    batches = audit["batches"]
    if not batches:
        raise RuntimeError("scale audit captured no batches")
    losses = {
        "reconstruction": float(epoch_row["recon"]),
        "quantization": float(epoch_row["quant"]),
        "collab": float(epoch_row["collab"]),
        "div": float(epoch_row["div"]),
        "total": float(epoch_row["loss"]),
    }
    grad_norm_share = {
        name: float(np.mean([batch["grad_norm_share"][name] for batch in batches]))
        for name in trainer.AUDIT_TERMS
    }
    grad_norm_mean = {
        name: float(np.mean([batch["grad_norm"][name] for batch in batches]))
        for name in trainer.AUDIT_TERMS
    }
    total_norm_mean = float(np.mean([batch["grad_norm_total"] for batch in batches]))

    embeddings = np.load(trainer.EMBEDDING_FILE).astype("float64")
    collab = np.load(REPO / letter2.COLLAB)["z"].astype("float64")
    payload = {
        "epochs": 1,
        "batch_size_per_rank": trainer.BATCH_SIZE_PER_RANK,
        "world_size": start.get("world_size", 1),
        "total_batch_size": start.get("total_batch_size"),
        "lr": trainer.LR,
        "lr_schedule": start.get("lr_schedule"),
        "optimizer": trainer.OPTIMIZER,
        "per_batch_optimizer_step": start.get("per_batch_optimizer_step"),
        "steps_per_epoch": start.get("steps_per_epoch"),
        "schedule_epochs": start.get("schedule_epochs"),
        "losses": losses,
        "grad_norm_share": grad_norm_share,
        "grad_norm_mean": grad_norm_mean,
        "grad_norm_total_mean": total_norm_mean,
        "grad_norm_scope": "encoder.rq.decoder",
        "weights": {
            "reconstruction": 1.0,
            "quantization": 1.0,
            "commitment_mu": trainer.BETA,
            "collab_alpha": letter2.COEFF_COLLAB,
            "diversity_beta": letter2.COEFF_DIV,
        },
        "audit_batches": len(batches),
        "input": {
            "main": {
                "path": str(trainer.EMBEDDING_FILE.relative_to(REPO)),
                "shape": list(embeddings.shape),
                "mean_squared_l2_norm": float((embeddings ** 2).sum(axis=1).mean()),
                "mean_l2_norm": float(np.linalg.norm(embeddings, axis=1).mean()),
            },
            "collab": {
                "path": letter2.COLLAB,
                "shape": list(collab.shape),
                "mean_squared_l2_norm": float((collab ** 2).sum(axis=1).mean()),
                "mean_l2_norm": float(np.linalg.norm(collab, axis=1).mean()),
            },
        },
        "collision_after_1_epoch": float(epoch_row["collision"]),
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = OUT.parent / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
