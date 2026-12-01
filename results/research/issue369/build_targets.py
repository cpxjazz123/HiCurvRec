"""Build the issue #369 frozen two-hop diffusion target table.

Reads the frozen 2018 training parquet, keeps each user's longest history plus its
target, and delegates graph/target construction to the candidate's own module so the
published table and the trainer share one implementation. Sparse, deterministic, no
dense all-item matrix.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/TIGER_2018_hop2diff_rq"
sys.path.insert(0, str(TREE))
import hop2diff as H  # noqa: E402

TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
ITEMS = REPO / "results/stage0_build_parquet_2018/items.parquet"
OUT = Path(__file__).resolve().parent / "hop2diff_targets.npz"
META = Path(__file__).resolve().parent / "hop2diff_targets_meta.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if sha256_file(TRAIN) != H.TRAIN_SHA256:
        raise SystemExit("training parquet hash mismatch")
    if sha256_file(ITEMS) != H.ITEMS_SHA256:
        raise SystemExit("item table hash mismatch")
    items = pd.read_parquet(ITEMS)
    item_ids = items["item_id"].to_numpy(dtype=np.int64)
    n_items = int(len(item_ids))
    if not np.array_equal(np.sort(item_ids), np.arange(n_items, dtype=np.int64)):
        raise SystemExit("item ids are not the contiguous 0..N-1 index")
    frame = pd.read_parquet(TRAIN)
    longest = frame.loc[frame.assign(hlen=frame["seen_history"].map(len)).groupby("user")["hlen"].idxmax()]
    sequences = [list(history) + [int(target)]
                 for history, target in zip(longest["seen_history"].to_numpy(),
                                            longest["target"].to_numpy(dtype=np.int64))]
    built = H.build_targets(sequences, n_items)
    if built["graph_sha256"] != H.GRAPH_SHA256:
        raise SystemExit("transition graph sha mismatch: " + built["graph_sha256"])
    edges = built["edges"]
    non_isolated = len({int(x) for x in edges[:, :2].reshape(-1)})
    anchor_ids = built["anchor_ids"]
    support_ids = built["support_ids"]
    probs = built["target_probs"]
    sums = probs.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-6):
        raise SystemExit("a target row does not sum to 1")
    digest = built["content_digest"]
    if digest != H.TARGETS_DIGEST:
        raise SystemExit(f"content digest drift: {digest}")
    np.savez(
        OUT,
        anchor_ids=anchor_ids,
        support_ids=support_ids,
        target_probs=probs,
        item_ids=built["item_ids"],
        train_sha256=np.asarray(H.TRAIN_SHA256),
        items_sha256=np.asarray(H.ITEMS_SHA256),
        graph_sha256=np.asarray(H.GRAPH_SHA256),
        content_digest=np.asarray(digest),
    )
    meta = {
        "issue": 369,
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "mechanism_source_sha256": sha256_file(TREE / "hop2diff.py"),
        "train_sha256": H.TRAIN_SHA256,
        "items_sha256": H.ITEMS_SHA256,
        "graph_sha256": H.GRAPH_SHA256,
        "content_digest": digest,
        "n_items": n_items,
        "edges": int(edges.shape[0]),
        "non_isolated_items": non_isolated,
        "isolated_items": n_items - non_isolated,
        "total_edge_weight": int(edges[:, 2].sum()),
        "anchors_with_target": int(anchor_ids.shape[0]),
        "top_k": H.TOP_K,
        "second_order_weight": H.SECOND_ORDER_WEIGHT,
        "temperature": H.TEMPERATURE,
        "min_row_sum": float(sums.min()),
        "max_row_sum": float(sums.max()),
        "artifact": str(OUT),
        "artifact_bytes": OUT.stat().st_size,
        "artifact_sha256": sha256_file(OUT),
    }
    META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
