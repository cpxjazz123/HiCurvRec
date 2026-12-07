"""Issue #871 100-epoch dynamics sentinel for Guided SID; no formal Stage2.

Runs the real entry for 100 epochs with per-batch updates and records the
guided-level codebook dynamics (active codes, perplexity, collision, O_pi/K_eff
with sigma^2 = Var(Z)) plus the checkpoint reload check.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

os.environ["GENREC_SINGLE_GPU"] = "1"

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = REPO / "results" / "research" / "issue871" / "sentinel"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 100
trainer.EVAL_INTERVAL = 5
trainer.NUM_WORKERS = 0

BUCKETS = REPO / "results" / "research" / "issue354" / "guided_sid_buckets.npz"


def reload_check() -> dict:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    bucket_all = torch.from_numpy(np.load(BUCKETS)["buckets"].astype(np.int64))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1],
                  distance=trainer.DISTANCE).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            live = diagnostics.codebook_diagnostics(
                model, torch.from_numpy(embeddings), bucket_all)
            restored = model.get_indices(
                torch.from_numpy(embeddings).to(device), infer_use_sk=False,
                first_codes=bucket_all.to(device)).cpu().numpy().astype(np.int64)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    result = {
        "checkpoint": str(trainer.CHECKPOINT.relative_to(REPO)),
        "exported_sid": str(trainer.OUTPUT_SID.relative_to(REPO)),
        "items": int(len(exported)),
        "differing_items": int((restored != exported).any(axis=1).sum()),
        "raw_collision": live["collision"],
        "reported_collision": checkpoint.get("collision"),
        "guided_index_matches": bool(torch.equal(
            torch.from_numpy(restored[:, 0]), bucket_all)),
        "diagnostics": live,
    }
    (OUT / "reload.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["differing_items"] != 0:
        raise RuntimeError("checkpoint reload changed semantic SIDs")
    return result


def main() -> None:
    trainer.main()

    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    details = next(row for row in rows if row.get("event") == "train_start_details")
    end = next(row for row in rows if row.get("event") == "train_end")
    train_rows = [row for row in rows if row.get("event") == "train"]
    evals = [row for row in train_rows if row["epoch"] % trainer.EVAL_INTERVAL == 0
             or row["epoch"] == trainer.EPOCHS]
    last = evals[-1]
    reload = reload_check()
    live = reload["diagnostics"]

    trend = [
        {
            "epoch": int(row["epoch"]),
            "collision": float(row["collision"]),
            "raw_unique": int(row["raw_unique"]),
            "level_unique": row.get("level_unique"),
            "recon": float(row["recon"]),
            "quantization": float(row.get("quant", 0.0)),
            "first_code_recon_grad": float(row.get("first_code_recon_grad", 0.0)),
            "lr": float(row["lr"]),
        }
        for row in evals
    ]
    payload = {
        "epochs": trainer.EPOCHS,
        "eval_interval": trainer.EVAL_INTERVAL,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "optimizer": trainer.OPTIMIZER,
        "weight_decay": trainer.WEIGHT_DECAY,
        "beta": trainer.BETA,
        "per_batch_optimizer_step": details.get("per_batch_optimizer_step"),
        "scheduler": details.get("scheduler"),
        "scheduler_step": details.get("scheduler_step"),
        "total_steps": details.get("total_steps"),
        "steps_per_epoch": details.get("steps_per_epoch"),
        "guided_level": 0,
        "guided_index_matches": reload["guided_index_matches"],
        "metrics": live,
        "trend": trend,
        "final_epoch_row": {key: last.get(key) for key in
                            ("epoch", "loss", "recon", "quant", "lr",
                             "first_code_recon_grad")},
        "train_end": {key: end.get(key) for key in
                      ("final_collision", "unique_after_extend", "total_wall_time_s")},
        "reload_differing_items": reload["differing_items"],
        "paper_levels": 6,
        "local_levels": trainer.CODEBOOK_NUM,
        "paper_codebook_size": 256,
        "bucket_budget": 255,
        "metrics_jsonl": str(trainer.METRICS_PATH.relative_to(REPO)),
        "policy": "50-100 epoch short-run diagnostics; not a formal Stage2 run",
    }
    output = OUT.parent / "dynamics_sentinel.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("epochs", "steps_per_epoch", "metrics", "reload_differing_items")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
