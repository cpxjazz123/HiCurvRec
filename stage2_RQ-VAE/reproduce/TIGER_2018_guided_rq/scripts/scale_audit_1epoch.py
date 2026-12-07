"""Issue #871 1-epoch scale audit for Guided SID; no formal Stage2 is started.

Runs the real ``train_rqvae.main`` for one epoch with per-batch updates, records
the reconstruction/quantisation losses and gradient shares, verifies the guided
first code equals the bucket label, and checks that the first codebook row
receives reconstruction gradient.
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

OUT = REPO / "results" / "research" / "issue871" / "run"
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

BUCKETS = REPO / "results" / "research" / "issue354" / "guided_sid_buckets.npz"


def post_diagnostics() -> dict:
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
    live["reload_differing_items"] = int((restored != exported).any(axis=1).sum())
    live["guided_index_matches"] = bool(torch.equal(
        torch.from_numpy(restored[:, 0]), bucket_all))
    return live


def main() -> None:
    audit: dict = {"batches": []}
    trainer.main(scale_audit=audit)

    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    details = next(row for row in rows if row.get("event") == "train_start_details")
    epoch_row = [row for row in rows if row.get("event") == "train"][-1]
    batches = audit["batches"]
    if not batches:
        raise RuntimeError("scale audit captured no batches")
    post = post_diagnostics()
    shares = {name: float(np.mean([b["grad_norm_share"][name] for b in batches]))
              for name in trainer.AUDIT_TERMS}
    payload = {
        "epochs": 1,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "optimizer": trainer.OPTIMIZER,
        "weight_decay": trainer.WEIGHT_DECAY,
        "beta": trainer.BETA,
        "per_batch_optimizer_step": bool(details.get("per_batch_optimizer_step")),
        "scheduler": details.get("scheduler"),
        "scheduler_step": details.get("scheduler_step"),
        "total_steps": details.get("total_steps"),
        "warmup_steps": details.get("warmup_steps"),
        "steps_per_epoch": int(details.get("steps_per_epoch", 0)),
        "losses": {"reconstruction": float(epoch_row["recon"]),
                   "quantization": float(epoch_row["quant"]),
                   "total": float(epoch_row["loss"])},
        "raw_auxiliary": {"quantization": float(epoch_row["quant"])},
        "grad_norm_share": shares,
        "grad_norm_scope": "encoder.rq.decoder",
        "weights": {"reconstruction": 1.0, "quantization": 1.0},
        "audit_batches": len(batches),
        "guided_index_matches": all(b["guided_index_matches"] for b in batches),
        "first_code_recon_grad": float(np.mean([b["first_code_recon_grad"] for b in batches])),
        "collision_after_1_epoch": float(epoch_row["collision"]),
        "raw_unique_after_1_epoch": int(epoch_row["raw_unique"]),
        "post_diagnostics": post,
        "paper_levels": 6,
        "local_levels": trainer.CODEBOOK_NUM,
        "paper_codebook_size": 256,
        "bucket_budget": 255,
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = OUT.parent / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
