"""Issue #790 internal smoke: one real-entry epoch, then reload/export regression.

This is not a formal Stage2 run.  It executes the candidate trainer for one
epoch on the frozen 2018 input, saves the final checkpoint/SID, reloads the
checkpoint in eval mode, and checks that the 9,922-item export is identical.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_adasid_rq"
sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as t  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    t.EPOCHS = 1
    t.main()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = t.maybe_apply_pca(t.load_embeddings(t.EMBEDDING_FILE), t.PCA_DIM, t.SEED)
    all_embeddings = torch.from_numpy(embeddings)
    raw = t.RQVAE(t._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    payload = torch.load(t.CHECKPOINT, map_location="cpu")
    raw.load_state_dict(payload["state_dict"])
    raw.eval()
    with torch.no_grad():
        reloaded = raw.get_indices(all_embeddings.to(device), infer_use_sk=False).cpu().numpy()
    sid = np.load(t.OUTPUT_SID)
    differing = int((reloaded != sid[:, :3]).any(axis=1).sum())
    report = {
        "issue": 790,
        "epochs": 1,
        "checkpoint": str(t.CHECKPOINT),
        "checkpoint_sha256": sha(t.CHECKPOINT),
        "sid": str(t.OUTPUT_SID),
        "sid_sha256": sha(t.OUTPUT_SID),
        "item_sids": str(t.OUTPUT_JSON),
        "item_sids_sha256": sha(t.OUTPUT_JSON),
        "rows": int(sid.shape[0]),
        "differing_items": differing,
        "reload_export_equal": differing == 0,
        "last_metrics": None,
        "config_sha256": t.CONFIG.sha256,
    }
    metrics = [json.loads(line) for line in t.METRICS_PATH.read_text().splitlines() if line]
    report["train_metrics"] = next(
        (row for row in reversed(metrics) if row.get("event") == "train"), None
    )
    report["last_metrics"] = metrics[-1] if metrics else None
    out = Path(__file__).resolve().parent / "SMOKE.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if differing:
        raise SystemExit("checkpoint reload export differs")


if __name__ == "__main__":
    main()
