"""Issue #854 100-epoch dynamics sentinel for HG-Rec; no formal Stage2.

Runs the real entry for 100 epochs with per-batch updates and the paper's
Instruments parameters, records the eval-epoch codebook dynamics (active codes,
perplexity, collision, Poincare O_pi/K_eff with sigma2=Var(Z)), then reloads the
checkpoint and verifies it reproduces the exported SID.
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

OUT = REPO / "results" / "research" / "issue854" / "sentinel"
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


def reload_check() -> dict:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    torch.set_float32_matmul_precision("high")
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
            restored = model.get_indices(
                torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    result = {
        "checkpoint": str(trainer.CHECKPOINT.relative_to(REPO)),
        "exported_sid": str(trainer.OUTPUT_SID.relative_to(REPO)),
        "items": int(len(exported)),
        "differing_items": int((restored != exported).any(axis=1).sum()),
        "raw_collision": float(1.0 - len(np.unique(restored, axis=0)) / len(restored)),
        "reported_collision": checkpoint.get("collision"),
        "radial_scale": [float(layer.radial_scale) for layer in model.rq.vq_layers],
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
    by_epoch = {row["epoch"]: row for row in train_rows}
    evals = [{**by_epoch.get(row["epoch"], {}), **row}
             for row in rows if row.get("event") == "eval"]
    if not evals:
        raise RuntimeError("sentinel recorded no eval epochs")
    last = evals[-1]
    final = train_rows[-1]

    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1],
                  distance=trainer.DISTANCE).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        live = diagnostics.codebook_diagnostics(model, torch.from_numpy(embeddings))
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    reload = reload_check()

    levels = live["levels"]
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
        "sigma2": live["sigma2"],
        "metric": live["metric"],
        "level_metrics": levels,
        "reload_differing_items": reload["differing_items"],
    }
    trend = [
        {
            "epoch": int(row["epoch"]),
            "collision": float(row["collision"]),
            "raw_unique": int(row["raw_unique"]),
            "level_unique": row.get("level_unique"),
            "recon": float(row.get("recon", 0.0)),
            "quantization": float(row.get("quantization", 0.0)),
            "commitment": float(row.get("commitment", 0.0)),
            "codebook": float(row.get("codebook", 0.0)),
            "lr": float(row.get("lr", 0.0)),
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
        "gradient_clip": trainer.GRADIENT_CLIP_NORM,
        "beta": trainer.BETA,
        "curvature": 1.0,
        "codebook_size": list(trainer.CODEBOOK_SIZE),
        "per_batch_optimizer_step": details.get("per_batch_optimizer_step"),
        "scheduler": details.get("scheduler"),
        "scheduler_step": details.get("scheduler_step"),
        "steps_per_epoch": details.get("steps_per_epoch"),
        "warmup_epochs": trainer.WARMUP_EPOCHS,
        "metrics": metrics,
        "trend": trend,
        "final_epoch_row": {key: final.get(key) for key in
                            ("epoch", "loss", "recon", "quantization",
                             "commitment", "codebook", "lr")},
        "train_end": {key: end.get(key) for key in
                      ("final_collision", "unique_after_extend", "total_wall_time_s")},
        "metrics_jsonl": str(trainer.METRICS_PATH.relative_to(REPO)),
        "policy": "50-100 epoch short-run diagnostics; not a formal Stage2 run",
    }
    output = OUT.parent / "dynamics_sentinel.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("epochs", "steps_per_epoch", "lr", "metrics")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
