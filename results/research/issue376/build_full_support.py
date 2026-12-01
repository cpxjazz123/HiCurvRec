"""Build the issue #376 full sparse diffusion support (external evidence builder)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/TIGER_2018_finehop_rq"
sys.path.insert(0, str(TREE))
import finehop as H  # noqa: E402

TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
ITEMS = REPO / "results/stage0_build_parquet_2018/items.parquet"
OUT = Path(__file__).resolve().parent / "full_support.npz"
META = Path(__file__).resolve().parent / "full_support_meta.json"


def main() -> None:
    if hashlib.sha256(TRAIN.read_bytes()).hexdigest() != H.TRAIN_SHA256:
        raise SystemExit("train parquet hash mismatch")
    if hashlib.sha256(ITEMS.read_bytes()).hexdigest() != H.ITEMS_SHA256:
        raise SystemExit("item table hash mismatch")
    items = pd.read_parquet(ITEMS)
    item_ids = items["item_id"].to_numpy(dtype=np.int64)
    n_items = len(item_ids)
    frame = pd.read_parquet(TRAIN)
    longest = frame.loc[frame.assign(hlen=frame["seen_history"].map(len)).groupby("user")["hlen"].idxmax()]
    sequences = [list(history) + [int(target)]
                 for history, target in zip(longest["seen_history"].to_numpy(),
                                            longest["target"].to_numpy(dtype=np.int64))]
    edges = H.transition_edges(sequences, n_items)
    graph_sha = H.graph_digest(edges)
    if graph_sha != H.GRAPH_SHA256:
        raise SystemExit("graph sha mismatch: " + graph_sha)
    indptr, indices, weights = H.full_support(edges, n_items)
    digest = H.support_digest(indptr, indices, weights, item_ids)
    np.savez(OUT, indptr=indptr, indices=indices, weights=weights, item_ids=item_ids,
             train_sha256=np.asarray(H.TRAIN_SHA256), items_sha256=np.asarray(H.ITEMS_SHA256),
             graph_sha256=np.asarray(H.GRAPH_SHA256), content_digest=np.asarray(digest))
    meta = {
        "issue": 376,
        "builder_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "mechanism_source_sha256": hashlib.sha256((TREE / "finehop.py").read_bytes()).hexdigest(),
        "train_sha256": H.TRAIN_SHA256,
        "items_sha256": H.ITEMS_SHA256,
        "graph_sha256": H.GRAPH_SHA256,
        "content_digest": digest,
        "n_items": n_items,
        "edges": int(len(edges)),
        "non_isolated_items": int(len({int(x) for x in edges[:, :2].reshape(-1)})),
        "support_entries": int(len(indices)),
        "mean_support": float(len(indices) / max(int((indptr[1:] > indptr[:-1]).sum()), 1)),
        "max_support": int(np.max(indptr[1:] - indptr[:-1])) if len(indptr) > 1 else 0,
        "artifact": str(OUT),
        "artifact_bytes": OUT.stat().st_size,
        "artifact_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
    }
    META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
