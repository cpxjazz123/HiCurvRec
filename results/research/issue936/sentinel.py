"""Issue #931: 50-epoch dynamics sentinel for QuaSID, real entry; not a formal Stage2."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_grit3_rq"
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results" / "research" / "issue936" / "sentinel"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "logs" / "training_metrics.jsonl"
trainer.EPOCHS = 1000
trainer.EVAL_INTERVAL = 5
trainer.NUM_WORKERS = 0


@torch.no_grad()
def diagnostics(model, embeddings: torch.Tensor) -> dict:
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    z = model.encoder(embeddings)
    sigma2 = float(z.var(dim=0, unbiased=False).mean())
    tokens = model.get_indices(embeddings, infer_use_sk=False).cpu().numpy().astype(np.int64)
    levels = []
    for level, layer in enumerate(model.rq.vq_layers):
        indices = torch.from_numpy(tokens[:, level]).to(device)
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        centers = layer.get_code_embs().double()
        dist2 = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
        kernel = torch.exp(-dist2 / (4.0 * sigma2))
        overlap = (prior[:, None] * prior[None, :] * kernel).sum()
        levels.append({
            "level": level,
            "used_codes": int((prior > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": float(overlap),
            "K_eff": float(1.0 / overlap),
            "sigma2": sigma2,
        })
    unique = int(len(np.unique(tokens, axis=0)))
    return {
        "levels": levels,
        "sigma2": sigma2,
        "sigma2_mode": "1.0*Var(Z)",
        "active_codes": [row["used_codes"] for row in levels],
        "perplexity": [row["perplexity"] for row in levels],
        "O_pi_per_level": [row["O_pi"] for row in levels],
        "K_eff_per_level": [row["K_eff"] for row in levels],
        "O_pi": max(row["O_pi"] for row in levels),
        "K_eff": min(row["K_eff"] for row in levels),
        "collision": float(1.0 - unique / len(tokens)),
        "raw_unique": unique,
        "items": int(len(tokens)),
        "assignment": "raw three-code tokens before export collision extension",
    }


def main() -> None:
    trainer.main(max_epochs=100)
    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    trend = [
        {key: row[key] for key in
         ("epoch", "collision", "raw_unique", "recon", "quant", "lr")}
        for row in rows
        if row.get("event") == "train" and "collision" in row
    ]
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1],
                  distance=trainer.DISTANCE).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        raw = model.get_indices(torch.from_numpy(embeddings).to(device),
                                infer_use_sk=False).cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)
    metrics = diagnostics(model, torch.from_numpy(embeddings))
    metrics["export_collision"] = float(
        1.0 - len(np.unique(exported, axis=0)) / len(exported))
    metrics["export_unique"] = int(len(np.unique(exported, axis=0)))
    payload = {
        "epochs": 100,
        "eval_interval": 5,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "optimizer": trainer.OPTIMIZER,
        "weight_decay": trainer.WEIGHT_DECAY,
        "beta": trainer.BETA,
        "lr_mix": 1e-3,
        "lr_transform": 2e-3,
        "spectral_bound": 2.0,
        "vq_type": "grit",
        "per_batch_optimizer_step": bool(start.get("per_batch_optimizer_step")),
        "scheduler": start.get("scheduler"),
        "steps_per_epoch": int(start.get("steps_per_epoch", 0)),
        "total_steps": int(start.get("total_steps", 0)),
        "warmup_steps": int(start.get("warmup_steps", 0)),
        "metrics": metrics,
        "trend": trend,
        "final_epoch_row": next(
            row for row in reversed(rows)
            if row.get("event") == "train" and row.get("epoch") == 50),
        "train_end": next(row for row in rows if row.get("event") == "train_end"),
        "reload_differing_items": int((raw != exported[:, :3]).any(axis=1).sum()),
        "reload_items": int(len(raw)),
        "sigma2_mode": "1.0*Var(Z)",
        "metrics_jsonl": str(trainer.METRICS_PATH.relative_to(REPO)),
        "policy": "50-100 epoch short-run diagnostics; not a formal Stage2 run",
    }
    output = REPO / "results" / "research" / "issue936" / "dynamics_sentinel.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "reload_differing_items":
                      payload["reload_differing_items"], "trend_tail": trend[-2:]},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
