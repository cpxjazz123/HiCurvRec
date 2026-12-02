"""Issue #465: reproduce the real first-level stratified initialization (no training)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphdisp as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _state_sha(state: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    root = G.repo_root()
    graph, ids = G.load_graph(root)
    disp, valid, degrees = G.dispersion(graph)
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    T.set_seed(T.SEED)
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1]).eval()
    T.initialize_tiger_weights(model)
    train_tensor = torch.from_numpy(embeddings[train_ids]).float()
    with torch.no_grad():
        encoded = model.encoder(train_tensor).numpy()
    centers, meta = G.stratified_centers(
        encoded, disp[train_ids], valid[train_ids],
        n_clusters=T.DISP_CENTERS, seed=T.DISP_SEED,
    )
    payload = {
        "schema": "genrec.issue465.real_init_evidence/1",
        "candidate": T.ARM_NAME,
        "training_steps": 0,
        "train_rows": int(len(train_ids)),
        "train_valid_rows": int(valid[train_ids].sum()),
        "train_ids_sha256": hashlib.sha256(
            np.ascontiguousarray(train_ids).tobytes()
        ).hexdigest(),
        "encoder_state_sha256": _state_sha(model.state_dict()),
        "graph_sha256": G.GRAPH_SHA256,
        "item_ids_sha256": G.ITEMS_SHA256,
        "train_sha256": G.TRAIN_SHA256,
        "disp_sha256": G.disp_sha256(disp, valid),
        "init": meta,
    }
    out = root / "results" / "research" / "issue465" / "init_evidence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "train_rows": payload["train_rows"],
        "train_valid_rows": payload["train_valid_rows"],
        "mode": meta["mode"],
        "quotas": meta["quotas"],
        "actual_centers": meta["actual_centers"],
        "fallback_centers": meta["fallback_centers"],
        "centers_sha256": meta["centers_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
