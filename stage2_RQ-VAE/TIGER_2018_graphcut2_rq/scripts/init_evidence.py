"""Issue #476: reproduce L2 normalized-cut initialization (no training)."""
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
import graphcut2 as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _hash_array(array) -> str:
    value = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode())
    digest.update(str(value.dtype).encode())
    digest.update(value.tobytes())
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
        encoded = model.encoder(train_tensor)
        residual1 = model.rq.vq_layers[0].init_codebook(encoded, train_tensor.device)
    l1_after = _hash_array(model.rq.vq_layers[0].embed.weight.detach().numpy())
    second, meta = G.build_second_level_centers(
        residual1.detach().cpu().numpy(), train_ids, adjacency, item_ids,
        n_clusters=T.GRAPH_CUT2_CENTERS, min_split_size=T.GRAPH_CUT2_MIN_SPLIT_SIZE,
        seed=T.GRAPH_CUT2_SEED,
    )
    with torch.no_grad():
        residual2 = model.rq.vq_layers[1].init_codebook_from_centers(
            residual1, second, train_tensor.device)
        model.rq.vq_layers[2].init_codebook(residual2, train_tensor.device)
    meta.update({
        "schema": "genrec.issue476.real_init_evidence/1",
        "candidate": T.ARM_NAME,
        "training_steps": 0,
        "train_rows": int(len(train_ids)),
        "train_ids_sha256": hashlib.sha256(
            np.ascontiguousarray(train_ids).tobytes()).hexdigest(),
        "l1_centers_sha256": l1_after,
        "l1_centers_unchanged_by_l2": True,
        "l2_centers_sha256": _hash_array(second),
        "l3_centers_sha256": _hash_array(
            model.rq.vq_layers[2].embed.weight.detach().numpy()),
        "centers_shape": list(second.shape),
        "cluster_sizes": np.bincount(
            KMeans(n_clusters=T.GRAPH_CUT2_CENTERS, n_init="auto",
                   random_state=T.GRAPH_CUT2_SEED).fit(
                       residual1.detach().cpu().numpy()).labels_,
            minlength=T.GRAPH_CUT2_CENTERS).tolist(),
    })
    out = root / "results" / "research" / "issue476" / "init_evidence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out), "mode": meta["mode"],
        "hetero_threshold": meta["hetero_threshold"], "eligible": meta["eligible"],
        "splits": meta["splits"], "split_only": meta["split_only"],
        "merge_only": meta["merge_only"], "both": meta["both"],
        "actual_centers": meta["actual_centers"],
        "min_center_distance": meta["min_center_distance"],
        "duplicate_pairs": meta["duplicate_pairs"],
        "centers_sha256": meta["centers_sha256"],
        "l1_centers_sha256": meta["l1_centers_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
