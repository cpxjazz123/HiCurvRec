"""Issue #862 1-epoch scale audit for DRQ; no formal Stage2 is started.

Runs the real ``train_rqvae.main`` for one epoch with per-batch updates and the
1000-epoch schedule horizon, records the continuous reconstruction loss and
gradient share, and checks that the RQ parameters receive no gradient and no
update.  The Stage-2 refit runs at the end of the entry, so the post-refit
diagnostics are recorded too.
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

OUT = REPO / "results" / "research" / "issue862" / "run"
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


def post_refit_diagnostics() -> dict:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            live = diagnostics.codebook_diagnostics(model, torch.from_numpy(embeddings))
            restored = model.get_indices(
                torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    live["reload_differing_items"] = int((restored != exported).any(axis=1).sum())
    live["reported_collision"] = checkpoint.get("collision")
    return live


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
    post = post_refit_diagnostics()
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
        "contrastive_weight": 0.0,
        "per_batch_optimizer_step": bool(details.get("per_batch_optimizer_step")),
        "scheduler": details.get("scheduler"),
        "scheduler_step": details.get("scheduler_step"),
        "schedule_epochs": details.get("schedule_epochs"),
        "total_steps": details.get("total_steps"),
        "steps_per_epoch": int(details.get("steps_per_epoch", 0)),
        "stage1_rq_in_graph": bool(details.get("stage1_rq_in_graph")),
        "losses": {"reconstruction": float(epoch_row["recon"]),
                   "total": float(epoch_row["loss"])},
        "raw_auxiliary": {"contrastive": 0.0},
        "grad_norm_share": shares,
        "grad_norm_scope": "encoder.decoder",
        "rq_zero_grad": all(b["rq_zero_grad"] for b in batches),
        "rq_unchanged": all(b["rq_unchanged"] for b in batches),
        "weights": {"reconstruction": 1.0, "contrastive": 0.0},
        "audit_batches": len(batches),
        "collision_after_1_epoch": float(eval_row["collision"]),
        "raw_unique_after_1_epoch": int(eval_row["raw_unique"]),
        "post_refit": post,
        "sigma2_mode": "1.0*Var(Z)",
        "paper_codebook_size": 4096,
        "local_codebook_size": list(trainer.CODEBOOK_SIZE),
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = OUT.parent / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
