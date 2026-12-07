"""Issue #817 1-epoch scale audit for HiD-VAE; no formal Stage2 is started.

Runs the real ``train_rqvae.main`` for one epoch with the paper-native
batch 128 / LR 3e-4 / per-batch update and records:

  * epoch-averaged ``losses`` for every term;
  * per-term gradient norms on tokenizer.encoder + tokenizer.rq +
    tokenizer.decoder for the first ``SCALE_AUDIT_BATCHES`` batches and their
    share of the total gradient norm;
  * the sentence-T5 input norm, so the reconstruction口径 is explicit.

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

import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results" / "research" / "issue817" / "run"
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
    terms = list(trainer.LOSS_TERMS)
    grad_norm_share = {
        name: float(np.mean([batch["grad_norm_share"][name] for batch in batches]))
        for name in terms
    }
    grad_norm_mean = {
        name: float(np.mean([batch["grad_norm"][name] for batch in batches]))
        for name in terms
    }
    total_norm_mean = float(np.mean([batch["grad_norm_total"] for batch in batches]))

    embeddings = np.load(trainer.EMBEDDING_FILE).astype("float64")
    payload = {
        "epochs": 1,
        "batch_size_per_rank": trainer.BATCH_SIZE_PER_RANK,
        "world_size": start.get("world_size", 1),
        "total_batch_size": start.get("total_batch_size"),
        "lr": trainer.LR,
        "optimizer": trainer.OPTIMIZER,
        "per_batch_optimizer_step": start.get("per_batch_optimizer_step"),
        "steps_per_epoch": start.get("steps_per_epoch"),
        "schedule_epochs": start.get("schedule_epochs"),
        "losses": {name: float(epoch_row[name]) for name in terms},
        "grad_norm_share": grad_norm_share,
        "grad_norm_mean": grad_norm_mean,
        "grad_norm_total_mean": total_norm_mean,
        "grad_norm_scope": "tokenizer.encoder + tokenizer.rq + tokenizer.decoder",
        "audit_batches": len(batches),
        "input": {
            "path": str(trainer.EMBEDDING_FILE.relative_to(REPO)),
            "shape": list(embeddings.shape),
            "mean_squared_l2_norm": float((embeddings ** 2).sum(axis=1).mean()),
            "mean_l2_norm": float(np.linalg.norm(embeddings, axis=1).mean()),
        },
        "collision_after_1_epoch": float(epoch_row["collision"]),
        "tag_cache_sha256": (start.get("tag_hierarchy") or {}).get("cache_sha256"),
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = OUT.parent / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
