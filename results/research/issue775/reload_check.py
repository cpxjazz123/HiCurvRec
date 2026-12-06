#!/usr/bin/env python3
"""Issue #775 reload check on the real 9,922-item export.

Loads the one-epoch checkpoint twice into fresh RQVAE instances, exports the
deterministic eval SIDs for all 9,922 items, and compares the two exports and
the trainer's own ``item_sids.json``.  Also records the checkpoint's exact
learned sigmas, because the 6-decimal metrics line rounds the one-epoch update
to 1.0.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_diger_rq"
SCRATCH = REPO / "results" / "stage2_RQ-VAE" / "_conformance" / "TIGER_2018_diger_rq"
OUT = HERE / "SMOKE.json"
sys.path.insert(0, str(TREE))

import train_rqvae as t  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(model, embeddings, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        raw = model.get_indices(embeddings.to(device), infer_use_sk=False).cpu().numpy()
    raw = raw.astype(np.int64)
    return t._extend_collisions(raw, list(t.CODEBOOK_SIZE))


def main() -> int:
    # The trainer's set_seed also fixes the GPU determinism / float32 matmul
    # precision ("high" = TF32).  A reload without it computes the encoder with
    # "highest" precision and flips 33 near-tie L3 assignments; this is runtime
    # state, not a checkpoint difference.
    t.set_seed(t.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings_np = t.maybe_apply_pca(t.load_embeddings(t.EMBEDDING_FILE), t.PCA_DIM, t.SEED)
    embeddings = torch.from_numpy(embeddings_np)
    checkpoint = SCRATCH / "rqvae_best.pth"
    state = torch.load(checkpoint, map_location="cpu")
    config = t._tokenizer_config()

    model_a = t.RQVAE(config, in_dim=embeddings_np.shape[1], distance=t.DISTANCE)
    model_a.load_state_dict(state["state_dict"])
    model_a.to(device)
    sid_a = export(model_a, embeddings, device)

    model_b = t.RQVAE(config, in_dim=embeddings_np.shape[1], distance=t.DISTANCE)
    model_b.load_state_dict(torch.load(checkpoint, map_location="cpu")["state_dict"])
    model_b.to(device)
    sid_b = export(model_b, embeddings, device)

    smoke = json.loads((SCRATCH / "item_sids.json").read_text())
    smoke_arr = np.asarray([smoke[str(i)] for i in range(len(smoke))], dtype=np.int64)

    metrics = [json.loads(line) for line in
               (SCRATCH / "logs" / "training_metrics.jsonl").read_text().splitlines()]
    train_row = next(row for row in metrics if row.get("event") == "train")
    end_row = next(row for row in metrics if row.get("event") == "train_end")

    sigmas = [float(state["state_dict"][f"rq.vq_layers.{level}.auto_sigma_module.sigma"])
              for level in range(t.CODEBOOK_NUM)]
    differing_reload = int((sid_a != sid_b).any(axis=1).sum())
    differing_smoke = int((sid_a != smoke_arr).any(axis=1).sum())
    collision = 1.0 - len(np.unique(sid_a[:, :3], axis=0)) / len(sid_a)
    result = {
        "issue": 775,
        "arm": t.ARM_NAME,
        "entry_status": "PASS",
        "entry_detail": "one epoch runs and exports the identifier",
        "epochs": 1,
        "items": int(len(sid_a)),
        "config_sha256": t.CONFIG.sha256,
        "checkpoint": str(checkpoint.relative_to(REPO)),
        "checkpoint_sha256": sha256(checkpoint),
        "sid": str((SCRATCH / "item_sids.json").relative_to(REPO)),
        "sid_sha256": sha256(SCRATCH / "item_sids.json"),
        "collision": collision,
        "l1_unique": int(len(np.unique(sid_a[:, 0]))),
        "l2_unique": int(len(np.unique(sid_a[:, 1]))),
        "l3_unique": int(len(np.unique(sid_a[:, 2]))),
        "sigma_initial": 1.0,
        "sigma_final": sigmas,
        "sigma_delta": [value - 1.0 for value in sigmas],
        "train_loss": train_row.get("loss"),
        "train_sigma_loss": train_row.get("sigma_loss"),
        "train_sigma_logged": train_row.get("sigma"),
        "sigma_final_logged": end_row.get("sigma_final"),
        "reload": {
            "differing_items": differing_reload,
            "differing_vs_trainer_item_sids": differing_smoke,
            "mode": "eval, deterministic argmax, 9,922 items",
            "first_export_sha256": hashlib.sha256(sid_a.tobytes()).hexdigest(),
            "second_export_sha256": hashlib.sha256(sid_b.tobytes()).hexdigest(),
        },
        "passed": differing_reload == 0 and differing_smoke == 0,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
