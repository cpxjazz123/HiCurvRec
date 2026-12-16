#!/usr/bin/env python3
"""Build the frozen MotifGraphSID structural-coordinate target.

The builder is deliberately outside the candidate tree (CLAUDE.md section 89b).
It uses only the outer 2018 training split:
  * last per-user row supplies the full outer training sequence;
  * remove each user's tail transition to form the prefix graph used to train
    the graph teacher and to estimate empirical next-purchase labels;
  * rebuild the full outer training graph to emit the fixed coordinates.
The teacher is trained once with a fixed seed and its normalized output is
frozen into results/research/motifgraphsid/motifgraphsid_target.npz.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_rq"
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_binary_csr(path: Path, expected_sha: str) -> sp.csr_matrix:
    M.verify_file_sha256(path, expected_sha, path.name)
    with np.load(path, allow_pickle=False) as data:
        missing = {"data", "indices", "indptr", "shape"}.difference(data.files)
        if missing:
            raise ValueError("graph CSR lacks " + ", ".join(sorted(missing)))
        data_values = np.asarray(data["data"])
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(value) for value in data["shape"])
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("frozen graph shape is not square")
    if indptr.shape != (shape[0] + 1,) or int(indptr[-1]) != len(indices) or len(indices) != len(data_values):
        raise ValueError("frozen graph CSR arrays disagree")
    if np.any(data_values <= 0):
        raise ValueError("frozen graph has non-positive entries")
    matrix = sp.csr_matrix((np.ones(len(data_values), dtype=np.int8), indices, indptr), shape=shape)
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("frozen graph is not symmetric")
    if matrix.diagonal().any():
        raise ValueError("frozen graph has self loops")
    matrix.eliminate_zeros()
    return matrix


def graph_from_edges(n: int, left: list[int], right: list[int]) -> sp.csr_matrix:
    if len(left) != len(right):
        raise ValueError("edge arrays must align")
    rows = np.asarray(left + right, dtype=np.int64)
    cols = np.asarray(right + left, dtype=np.int64)
    if len(rows) and np.any(rows == cols):
        raise ValueError("prefix graph contains a self loop")
    matrix = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    matrix.sum_duplicates()
    matrix.data[:] = 1
    matrix.eliminate_zeros()
    return matrix


def main() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(M.SEED)
    np.random.seed(M.SEED)
    target_path = HERE / "motifgraphsid_target.npz"
    stats_path = HERE / "motifgraphsid_target_stats.json"

    graph_path = REPO / "assets" / "behavior_graph_2018" / "undirected.npz"
    item_path = REPO / "assets" / "behavior_graph_2018" / "item_ids.npy"
    train_path = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
    embedding_path = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    M.verify_file_sha256(item_path, M.ITEMS_SHA256, "item_ids")
    M.verify_file_sha256(train_path, M.TRAIN_SHA256, "train.parquet")
    M.verify_file_sha256(embedding_path, M.EMBEDDING_SHA256, "stage1 embeddings")
    full_graph = load_binary_csr(graph_path, M.GRAPH_SHA256)
    n = full_graph.shape[0]
    item_ids = np.asarray(np.load(item_path, allow_pickle=False), dtype=np.int64)
    if item_ids.shape != (n,) or not np.array_equal(item_ids, np.arange(n, dtype=np.int64)):
        raise ValueError("frozen item_ids.npy is not the contiguous item table")
    embeddings = np.asarray(np.load(embedding_path, allow_pickle=False), dtype=np.float32)
    if embeddings.shape[0] != n:
        raise ValueError("embedding table row count disagrees with graph nodes")

    frame = pd.read_parquet(train_path)
    last = frame.groupby("user", sort=False).tail(1)
    prefix_left: list[int] = []
    prefix_right: list[int] = []
    full_left: list[int] = []
    full_right: list[int] = []
    anchors: list[int] = []
    targets: list[int] = []
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history]
        target_id = int(target)
        if not sequence:
            raise ValueError("last training row has an empty history")
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left != right:
                prefix_left.append(left)
                prefix_right.append(right)
                full_left.append(left)
                full_right.append(right)
        if sequence[-1] != target_id:
            full_left.append(sequence[-1])
            full_right.append(target_id)
        anchors.append(sequence[-1])
        targets.append(target_id)
    prefix_graph = graph_from_edges(n, prefix_left, prefix_right)
    reconstructed_full = graph_from_edges(n, full_left, full_right)
    if (reconstructed_full - full_graph).nnz or (full_graph - reconstructed_full).nnz:
        raise ValueError("reconstructed full training graph disagrees with frozen graph")
    print(
        f"[build] nodes={n} prefix_edges={prefix_graph.nnz // 2} full_edges={full_graph.nnz // 2} "
        f"heldout_events={len(anchors)}",
        flush=True,
    )

    t0 = time.time()
    prefix_weights = M.motif_edge_weights(prefix_graph)
    print(f"[build] prefix motif weights {time.time() - t0:.2f}s", flush=True)
    t0 = time.time()
    full_weights = M.motif_edge_weights(full_graph)
    print(f"[build] full motif weights {time.time() - t0:.2f}s", flush=True)
    prefix_ops = {name: M.motif_diffusion(prefix_weights[name], second_order=M.SECOND_ORDER)
                  for name in M.MOTIF_NAMES}
    full_ops = {name: M.motif_diffusion(full_weights[name], second_order=M.SECOND_ORDER)
                for name in M.MOTIF_NAMES}
    prefix_valid = M.nonempty_row_mask(prefix_ops)
    full_valid = M.nonempty_row_mask(full_ops)
    print(
        f"[build] prefix_ctx={int(prefix_valid.sum())} full_ctx={int(full_valid.sum())}",
        flush=True,
    )

    probabilities, support, kept = M.empirical_next_purchase_distributions(
        anchors, targets, n, min_support=M.PAIR_MIN_SUPPORT
    )
    eligible = kept & prefix_valid
    print(
        f"[build] anchors_with_support={int(kept.sum())} eligible={int(eligible.sum())} "
        f"min_support={M.PAIR_MIN_SUPPORT}",
        flush=True,
    )
    if int(eligible.sum()) < 2:
        raise RuntimeError("not enough eligible anchors for graph teacher training")
    pair_i, pair_j = M.sample_unordered_pairs(
        np.flatnonzero(eligible), max_pairs=M.PAIR_SAMPLE_SIZE, seed=M.SEED
    )
    labels = M.build_pair_labels(probabilities, eligible, pair_i, pair_j)
    print(
        f"[build] pairs={len(pair_i)} label_mean={float(labels.mean()):.6f} "
        f"label_std={float(labels.std()):.6f}",
        flush=True,
    )

    prefix_sums = M.aggregate_neighbour_features(
        [prefix_ops[name] for name in M.MOTIF_NAMES], embeddings
    )
    teacher, final_loss = M.train_motif_teacher(
        prefix_sums, pair_i, pair_j, labels,
        channel_dim=M.TEACHER_CHANNEL_DIM,
        fuse_hidden=M.TEACHER_FUSE_HIDDEN,
        epochs=M.TEACHER_EPOCHS,
        lr=M.TEACHER_LR,
        weight_decay=M.TEACHER_WEIGHT_DECAY,
        seed=M.SEED,
        device="cpu",
        log_every=20,
    )
    print(f"[build] teacher final loss={final_loss:.8f}", flush=True)
    full_sums = M.aggregate_neighbour_features(
        [full_ops[name] for name in M.MOTIF_NAMES], embeddings
    )
    raw_coords = M.teacher_coordinates(teacher, full_sums)
    coords = M.normalise_coordinates(raw_coords, full_valid)
    if np.any(coords[~full_valid] != 0.0):
        raise RuntimeError("invalid coordinates are not zero")
    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": M.SEED,
        "coord_dim": M.COORD_DIM,
        "second_order": M.SECOND_ORDER,
        "support_min": M.PAIR_MIN_SUPPORT,
        "pair_count": int(len(pair_i)),
    }
    digest = M.compute_target_digest(coords, full_valid.astype(np.uint8),
                                     np.arange(n, dtype=np.int64), header)
    np.savez(
        target_path,
        coords=coords.astype(np.float32),
        valid=full_valid.astype(np.uint8),
        item_ids=np.arange(n, dtype=np.int64),
        content_digest=np.array(digest),
        graph_sha256=np.array(M.GRAPH_SHA256),
        train_sha256=np.array(M.TRAIN_SHA256),
        items_sha256=np.array(M.ITEMS_SHA256),
        embedding_sha256=np.array(M.EMBEDDING_SHA256),
        seed=np.array(M.SEED, dtype=np.int64),
        coord_dim=np.array(M.COORD_DIM, dtype=np.int64),
        second_order=np.array(M.SECOND_ORDER, dtype=np.float64),
        support_min=np.array(M.PAIR_MIN_SUPPORT, dtype=np.int64),
        pair_count=np.array(len(pair_i), dtype=np.int64),
    )
    target_sha = sha256(target_path)
    stats = {
        "schema": "genrec.motifgraphsid.target_stats/1",
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": target_sha,
        "content_digest": digest,
        "inputs": {
            "graph_sha256": M.GRAPH_SHA256,
            "train_sha256": M.TRAIN_SHA256,
            "items_sha256": M.ITEMS_SHA256,
            "embedding_sha256": M.EMBEDDING_SHA256,
        },
        "nodes": n,
        "edges": {"prefix": int(prefix_graph.nnz // 2), "full": int(full_graph.nnz // 2)},
        "heldout_events": len(anchors),
        "motif_edges": {
            name: {
                "prefix_nonzero_edges": int(prefix_weights[name].nnz // 2),
                "full_nonzero_edges": int(full_weights[name].nnz // 2),
                "prefix_edge_weight_sum": float(prefix_weights[name].sum() / 2.0),
                "full_edge_weight_sum": float(full_weights[name].sum() / 2.0),
            }
            for name in M.MOTIF_NAMES
        },
        "operators": {
            name: {
                "prefix_nnz": int(prefix_ops[name].nnz),
                "full_nnz": int(full_ops[name].nnz),
                "prefix_nonempty_rows": int((np.diff(prefix_ops[name].indptr) > 0).sum()),
                "full_nonempty_rows": int((np.diff(full_ops[name].indptr) > 0).sum()),
            }
            for name in M.MOTIF_NAMES
        },
        "coverage": {
            "prefix_context": int(prefix_valid.sum()),
            "full_context": int(full_valid.sum()),
            "eligible_anchor_items": int(eligible.sum()),
            "heldout_anchor_items": int(kept.sum()),
            "heldout_events_with_support": int(support[kept].sum()),
        },
        "teacher": {
            "motifs": list(M.MOTIF_NAMES),
            "second_order": M.SECOND_ORDER,
            "channel_dim": M.TEACHER_CHANNEL_DIM,
            "fuse_hidden": M.TEACHER_FUSE_HIDDEN,
            "epochs": M.TEACHER_EPOCHS,
            "lr": M.TEACHER_LR,
            "weight_decay": M.TEACHER_WEIGHT_DECAY,
            "seed": M.SEED,
            "support_min": M.PAIR_MIN_SUPPORT,
            "pair_count": int(len(pair_i)),
            "label_mean": float(labels.mean()),
            "label_std": float(labels.std()),
            "final_loss": float(final_loss),
        },
        "valid_coordinate_norm_min": float(np.linalg.norm(coords[full_valid], axis=1).min()),
        "valid_coordinate_norm_max": float(np.linalg.norm(coords[full_valid], axis=1).max()),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"target_sha256": target_sha, "content_digest": digest,
                      "stats_path": str(stats_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
