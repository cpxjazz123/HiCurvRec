"""Issue #471: reproduce the real normalized-cut first-level initialization (no training)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcut as G  # noqa: E402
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
    adjacency, item_ids = G.load_graph(root)
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    T.set_seed(T.SEED)
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1]).eval()
    T.initialize_tiger_weights(model)
    train_tensor = torch.from_numpy(embeddings[train_ids]).float()
    with torch.no_grad():
        encoded = model.encoder(train_tensor).numpy()
    centers, meta = G.build_first_level_centers(
        encoded, train_ids, adjacency, item_ids,
        n_clusters=T.GRAPH_CUT_CENTERS,
        threshold_multiplier=T.GRAPH_CUT_THRESHOLD_MULTIPLIER,
        seed=T.GRAPH_CUT_SEED,
    )
    labels = KMeans(n_clusters=T.GRAPH_CUT_CENTERS, n_init="auto",
                    random_state=42).fit(encoded).labels_
    meta.update({
        "schema": "genrec.issue474.real_init_evidence/1",
        "candidate": T.ARM_NAME,
        "training_steps": 0,
        "train_rows": int(len(train_ids)),
        "train_ids_sha256": hashlib.sha256(
            np.ascontiguousarray(train_ids).tobytes()).hexdigest(),
        "encoder_state_sha256": _state_sha(model.state_dict()),
        "centers_shape": list(centers.shape),
        "cluster_sizes": np.bincount(labels, minlength=T.GRAPH_CUT_CENTERS).tolist(),
    })
    out = root / "results" / "research" / "issue474" / "init_evidence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "mode": meta["mode"],
        "threshold": meta["threshold"],
        "overloaded": meta["overloaded"],
        "splits": meta["splits"],
        "actual_centers": meta["actual_centers"],
        "min_center_distance": meta["min_center_distance"],
        "duplicate_pairs": meta["duplicate_pairs"],
        "centers_sha256": meta["centers_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
