"""Issue #959 50-epoch dynamics sentinel for PAT; no formal Stage2 is started.

Runs the real entry for 50 epochs with per-batch updates and records per-level
active codes/perplexity/collision, O_pi/K_eff with Var(Z), the popularity-
weighted token entropy/concentration and the checkpoint reload check.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

os.environ["GENREC_SINGLE_GPU"] = "1"

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results" / "research" / "issue959" / "sentinel"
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


def popularity_array() -> torch.Tensor:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    frame = pd.read_parquet(trainer.TRAIN_FILE)
    counts = frame["target"].value_counts()
    pop = np.zeros(len(embeddings), dtype=np.float32)
    pop[counts.index.to_numpy(dtype=np.int64)] = counts.to_numpy(dtype=np.float32)
    return torch.from_numpy(pop / pop.mean())


def _jsonable_pat(value):
    if isinstance(value, dict):
        value = dict(value)
        if hasattr(value.get("ema_readout"), "tolist"):
            value["ema_readout"] = value["ema_readout"].tolist()
    return value


def reload_check() -> dict:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        live = diagnostics.codebook_diagnostics(model, torch.from_numpy(embeddings))
        restored = model.get_indices(
            torch.from_numpy(embeddings).to(device), infer_use_sk=False
        ).cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    result = {
        "checkpoint": str(trainer.CHECKPOINT.relative_to(REPO)),
        "exported_sid": str(trainer.OUTPUT_SID.relative_to(REPO)),
        "items": int(len(exported)),
        "differing_items": int((restored != exported).any(axis=1).sum()),
        "raw_collision": live["collision"],
        "reported_collision": checkpoint.get("collision"),
        "diagnostics": live,
        "popularity": diagnostics.popularity_diagnostics(
            torch.from_numpy(restored), popularity_array()),
        "pat": _jsonable_pat(checkpoint.get("pat")),
        "popularity_checkpoint": checkpoint.get("popularity"),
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
    end = next(row for row in rows if row.get("event") == "train_end")
    train_rows = [row for row in rows if row.get("event") == "train"]
    if not train_rows:
        raise RuntimeError("sentinel recorded no train epochs")
    reload = reload_check()
    live = reload["diagnostics"]

    trend = [
        {
            "epoch": int(row["epoch"]),
            "collision": float(row["collision"]),
            "raw_unique": int(row["raw_unique"]),
            "recon": float(row.get("recon", 0.0)),
            "quant": float(row.get("quant", 0.0)),
            "pat": float(row.get("pat", 0.0)),
            "lr": float(row.get("lr", 0.0)),
        }
        for row in train_rows if "collision" in row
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
        "commit_weight": start.get("commit_weight", 1.0),
        "gradient_clip_norm": trainer.GRADIENT_CLIP_NORM,
        "per_batch_optimizer_step": start.get("per_batch_optimizer_step"),
        "scheduler": start.get("scheduler"),
        "steps_per_epoch": start.get("steps_per_epoch"),
        "total_steps": start.get("total_steps"),
        "warmup_steps": start.get("warmup_steps"),
        "pat_lambda": trainer.PAT_LAMBDA,
        "pat_tau": trainer.PAT_TAU,
        "pat_kc": trainer.PAT_KC,
        "pat_corpus_items": start.get("pat_corpus_items"),
        "pat_schedule": start.get("pat_schedule"),
        "metrics": live,
        "popularity": reload["popularity"],
        "popularity_checkpoint": reload["popularity_checkpoint"],
        "pat": reload["pat"],
        "trend": trend,
        "final_epoch_row": {key: train_rows[-1].get(key) for key in
                            ("epoch", "loss", "recon", "quant", "pat", "lr")},
        "train_end": {key: end.get(key) for key in
                      ("final_collision", "unique_after_extend", "total_wall_time_s")},
        "reload_differing_items": reload["differing_items"],
        "sigma2_mode": "1.0*Var(Z)",
        "metrics_jsonl": str(trainer.METRICS_PATH.relative_to(REPO)),
        "policy": "50-100 epoch short-run diagnostics; not a formal Stage2 run",
    }
    output = OUT.parent / "dynamics_sentinel.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("epochs", "steps_per_epoch", "metrics", "popularity",
                       "reload_differing_items")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
