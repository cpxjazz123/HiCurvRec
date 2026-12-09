"""Issue #965 1-epoch scale audit for SimCIT; no formal Stage2 is started."""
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
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results" / "research" / "issue965" / "scale_audit_run"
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


def post_diagnostics() -> dict:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        live = diagnostics.codebook_diagnostics(model, torch.from_numpy(embeddings))
        restored = model.get_indices(torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    live["reload_differing_items"] = int((restored != exported).any(axis=1).sum())
    live["checkpoint_simcit"] = checkpoint.get("simcit")
    return live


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
    group_shares = {name: float(np.mean([b["grad_norm_share"][name] for b in batches]))
                    for name in ("encoder", "projection", "quantizer")}
    payload = {
        "epochs": 1,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR,
        "optimizer": "Adam",
        "weight_decay": trainer.WEIGHT_DECAY,
        "tau": trainer.TAU,
        "alpha_init": trainer.ALPHA_INIT,
        "alpha_final": trainer.ALPHA_FINAL,
        "gradient_clip_norm": trainer.GRADIENT_CLIP_NORM,
        "per_batch_optimizer_step": bool(start.get("per_batch_optimizer_step")),
        "scheduler": start.get("scheduler"),
        "steps_per_epoch": int(start.get("steps_per_epoch", 0)),
        "total_steps": int(start.get("total_steps", 0)),
        "losses": {
            "contrastive": float(np.mean([b["losses"]["contrastive"] for b in batches])),
            "reconstruction": 0.0,
            "quantization": 0.0,
        },
        "grad_norm_share": {
            "contrastive": 1.0,
            "reconstruction": 0.0,
            "quantization": 0.0,
            **group_shares,
        },
        "grad_norm_scope": "encoder/projection/quantizer",
        "normalization_checked": True,
        "imbalance_note": (
            "SimCIT has no reconstruction, commitment or quantisation loss (paper L121-126: "
            "the NT-Xent objective is final, 'without any other regularization terms'). "
            "reconstruction/quantization are therefore registered as absent zero terms, so the "
            "audit's auxiliary-vs-primary ratio is degenerate by construction; the only "
            "optimisation signal is contrastive and the encoder/projection/quantizer shares are "
            "the measured split of that single loss."
        ),
        "audit_batches": len(batches),
        "collision_after_1_epoch": float(epoch_row["collision"]),
        "raw_unique_after_1_epoch": int(epoch_row["raw_unique"]),
        "post_diagnostics": post,
        "sigma2_mode": "1.0*Var(Z)",
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    output = OUT.parent / "scale_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("steps_per_epoch", "losses", "grad_norm_share",
                       "collision_after_1_epoch", "post_diagnostics")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
