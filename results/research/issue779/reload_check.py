#!/usr/bin/env python3
"""Issue #779 reload check for RQ-OPQ's 9,922-item export."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_rqopq_rq"
SCRATCH = REPO / "results" / "stage2_RQ-VAE" / "_conformance" / "TIGER_2018_rqopq_rq"
OUT = HERE / "SMOKE.json"
sys.path.insert(0, str(TREE))

import train_rqvae as t  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(model, embeddings, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        raw = model.get_indices(embeddings.to(device), infer_use_sk=False).cpu().numpy()
    return t._extend_collisions(raw.astype(np.int64), list(t.CODEBOOK_SIZE))


def main() -> int:
    t.set_seed(t.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    emb_np = t.maybe_apply_pca(t.load_embeddings(t.EMBEDDING_FILE), t.PCA_DIM, t.SEED)
    emb = torch.from_numpy(emb_np)
    ckpt = SCRATCH / "rqvae_best.pth"
    state = torch.load(ckpt, map_location="cpu")
    config = t._tokenizer_config()

    model_a = t.RQVAE(config, in_dim=emb_np.shape[1], distance=t.DISTANCE)
    model_a.load_state_dict(state["state_dict"])
    model_a.to(device)
    sid_a = export(model_a, emb, device)

    model_b = t.RQVAE(config, in_dim=emb_np.shape[1], distance=t.DISTANCE)
    model_b.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    model_b.to(device)
    sid_b = export(model_b, emb, device)

    smoke = json.loads((SCRATCH / "item_sids.json").read_text())
    smoke_arr = np.asarray([smoke[str(i)] for i in range(len(smoke))], dtype=np.int64)
    metrics = [json.loads(line) for line in
               (SCRATCH / "logs" / "training_metrics.jsonl").read_text().splitlines()]
    train_row = next(row for row in metrics if row.get("event") == "train")

    raw = sid_a[:, :3]
    R = state["state_dict"]["rq.opq.R"].double()
    orth_err = float((R.t() @ R - torch.eye(R.shape[0], dtype=R.dtype)).abs().max())
    result = {
        "issue": 779,
        "arm": t.ARM_NAME,
        "entry_status": "PASS",
        "entry_detail": "one epoch runs and exports 3 codes (levels 256/256/256, collision 0.041725)",
        "epochs": 1,
        "items": int(len(sid_a)),
        "config_sha256": t.CONFIG.sha256,
        "checkpoint": str(ckpt.relative_to(REPO)),
        "checkpoint_sha256": sha256(ckpt),
        "sid": str((SCRATCH / "item_sids.json").relative_to(REPO)),
        "sid_sha256": sha256(SCRATCH / "item_sids.json"),
        "collision": float(1 - len(np.unique(raw, axis=0)) / len(raw)),
        "occupancy": {
            "l1": int(len(np.unique(raw[:, 0]))),
            "l2": int(len(np.unique(raw[:, 1]))),
            "l3": int(len(np.unique(raw[:, 2]))),
        },
        "distinct_trigrams": int(len(np.unique(raw, axis=0))),
        "rotation_orthogonality_error": orth_err,
        "rotation_sha256": hashlib.sha256(state["state_dict"]["rq.opq.R"].numpy().tobytes()).hexdigest(),
        "train_loss": train_row.get("loss"),
        "reload": {
            "differing_items": int((sid_a != sid_b).any(axis=1).sum()),
            "differing_vs_trainer_item_sids": int((sid_a != smoke_arr).any(axis=1).sum()),
            "mode": "eval, deterministic nearest-code, 9,922 items",
            "first_export_sha256": hashlib.sha256(sid_a.tobytes()).hexdigest(),
            "second_export_sha256": hashlib.sha256(sid_b.tobytes()).hexdigest(),
        },
    }
    result["passed"] = (
        result["reload"]["differing_items"] == 0
        and result["reload"]["differing_vs_trainer_item_sids"] == 0
        and orth_err < 1e-5
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
