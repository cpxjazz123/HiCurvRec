"""Issue #931: 1-epoch scale audit for QuaSID, real entry; no formal Stage2."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_quasid2_rq"
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results" / "research" / "issue931" / "run"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "logs" / "training_metrics.jsonl"
trainer.EPOCHS = 1
trainer.EVAL_INTERVAL = 1
trainer.NUM_WORKERS = 0


def post_diagnostics() -> dict:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    features = torch.from_numpy(embeddings)
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1],
                  distance=trainer.DISTANCE).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        raw = model.get_indices(features.to(device), infer_use_sk=False)
    restored = raw.cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)
    return {
        "reload_differing_items": int((restored != exported[:, :3]).any(axis=1).sum()),
        "restored_items": int(len(restored)),
        "restored_sha256": hashlib.sha256(restored.tobytes()).hexdigest(),
        "exported_sha256": hashlib.sha256(exported.tobytes()).hexdigest(),
    }


def main() -> None:
    audit: dict = {"batches": []}
    trainer.main(scale_audit=audit)
    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    epoch_row = [row for row in rows if row.get("event") == "train" and row.get("epoch") == 1][-1]
    batches = audit["batches"]
    if not batches:
        raise RuntimeError("scale audit captured no batches")
    post = post_diagnostics()
    names = ("reconstruction", "quantization", "cl", "hamr")
    shares = {name: float(np.mean([b["grad_norm_share"][name] for b in batches]))
              for name in names}
    losses = {name: float(np.mean([b["losses"][name] for b in batches]))
              for name in names}
    payload = {
        "epochs": 1,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "optimizer": trainer.OPTIMIZER,
        "weight_decay": trainer.WEIGHT_DECAY,
        "beta": trainer.BETA,
        "lambda_cl": 0.1,
        "lambda_full": 0.2,
        "lambda_partial": 0.1,
        "pair_batch": 2048,
        "per_batch_optimizer_step": bool(start.get("per_batch_optimizer_step")),
        "scheduler": start.get("scheduler"),
        "steps_per_epoch": int(start.get("steps_per_epoch", 0)),
        "total_steps": int(start.get("total_steps", 0)),
        "warmup_steps": int(start.get("warmup_steps", 0)),
        "losses": losses,
        "epoch_row_losses": {name: float(epoch_row[name]) for name in
                             ("recon", "quant", "cl", "hamr", "loss")},
        "grad_norm_share": shares,
        "grad_norm_scope": "encoder.rq.decoder",
        "audit_batches": len(batches),
        "collision_after_1_epoch": float(epoch_row["collision"]),
        "raw_unique_after_1_epoch": int(epoch_row["raw_unique"]),
        "post_diagnostics": post,
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = REPO / "results" / "research" / "issue931" / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("losses", "grad_norm_share", "steps_per_epoch",
                       "collision_after_1_epoch", "post_diagnostics")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
