"""Issue #819 50-100 epoch dynamics sentinel for MME-SID; no formal Stage2.

Runs the real ``train_rqvae.main`` for 100 epochs with the official MM-RQ-VAE
coupled parameters (batch 1024, LR 2e-4, per-batch updates).  The sentinel is
the first 100 epochs of the production ``SCHEDULE_EPOCHS=1000`` schedule.
Every 5 epochs the trainer evaluates all 9,922 items and records per-level
active codes, perplexity, O_pi / K_eff (empirical prior, sigma2=1.0) and the
three-code collision rate for the semantic branch (the exported SID); the
collaborative branch is recorded as an extra diagnostic.

Usage: ``python3.9 scripts/sentinel_dynamics.py``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402

OUT = REPO / "results" / "research" / "issue819" / "run"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 100
trainer.SCHEDULE_EPOCHS = 1000
trainer.WARMUP_EPOCHS = 50
trainer.EVAL_INTERVAL = 5
trainer.NUM_WORKERS = 0


def main() -> None:
    trainer.main()

    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    evals = [row for row in rows if row.get("event") == "train" and "dynamics" in row]
    if not evals:
        raise RuntimeError("sentinel recorded no eval epochs")
    last = evals[-1]
    levels = last["dynamics"]["levels"]
    metrics = {
        "active_codes": [row["used_codes"] for row in levels],
        "perplexity": [row["perplexity"] for row in levels],
        "O_pi_per_level": [row["O_pi"] for row in levels],
        "K_eff_per_level": [row["K_eff"] for row in levels],
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(last["collision"]),
        "raw_unique": int(last["raw_unique"]),
        "items": int(last["raw_total"]),
        "sigma2": float(last["dynamics"]["sigma2"]),
        "level_metrics": levels,
    }
    if "collab_dynamics" in last:
        collab_levels = last["collab_dynamics"]["levels"]
        metrics["collab_active_codes"] = [row["used_codes"] for row in collab_levels]
        metrics["collab_K_eff_per_level"] = [row["K_eff"] for row in collab_levels]
    trend = [
        {
            "epoch": int(row["epoch"]),
            "collision": float(row["collision"]),
            "raw_unique": int(row["raw_unique"]),
            "active_codes": [level["used_codes"] for level in row["dynamics"]["levels"]],
            "perplexity": [level["perplexity"] for level in row["dynamics"]["levels"]],
            "K_eff": [level["K_eff"] for level in row["dynamics"]["levels"]],
            "recon": float(row["recon"]),
            "main_mmd": float(row["mme_mmd_main"]),
            "collab_mmd": float(row["mme_mmd_collab"]),
            "quant": float(row["mme_quant"]),
            "align": float(row["mme_align"]),
            "lr": float(row.get("lr", 0.0)),
        }
        for row in evals
    ]
    payload = {
        "epochs": trainer.EPOCHS,
        "eval_interval": trainer.EVAL_INTERVAL,
        "warmup_epochs": trainer.WARMUP_EPOCHS,
        "schedule_epochs": trainer.SCHEDULE_EPOCHS,
        "batch_size_per_rank": trainer.BATCH_SIZE_PER_RANK,
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "per_batch_optimizer_step": start.get("per_batch_optimizer_step"),
        "steps_per_epoch": start.get("steps_per_epoch"),
        "metrics": metrics,
        "trend": trend,
        "metrics_jsonl": str(trainer.METRICS_PATH.relative_to(REPO)),
        "policy": "50-100 epoch short-run diagnostics; not a formal Stage2 run",
    }
    output = OUT.parent / "dynamics_sentinel.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("epochs", "batch_size_per_rank", "lr", "metrics")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
