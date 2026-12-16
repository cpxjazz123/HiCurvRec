#!/usr/bin/env python3
"""Build the frozen MotifGraphSID v10 joint hyperbolic motif-fusion target."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v10_hyperbolic_rq"
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(M.SEED)
    np.random.seed(M.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    target_path = HERE / "motifgraphsid_target_v10_hyperbolic.npz"
    stats_path = HERE / "motifgraphsid_target_v10_hyperbolic_stats.json"
    base_path = HERE / "motifgraphsid_target_v3.npz"

    graph_path = REPO / "assets" / "behavior_graph_2018" / "undirected.npz"
    item_path = REPO / "assets" / "behavior_graph_2018" / "item_ids.npy"
    train_path = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
    valid_path = REPO / "results" / "stage0_build_parquet_2018" / "valid.parquet"
    embedding_path = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    M.verify_file_sha256(graph_path, M.GRAPH_SHA256, "graph")
    M.verify_file_sha256(item_path, M.ITEMS_SHA256, "item_ids")
    M.verify_file_sha256(train_path, M.TRAIN_SHA256, "train.parquet")
    M.verify_file_sha256(embedding_path, M.EMBEDDING_SHA256, "stage1 embeddings")
    if base_path.is_file():
        M.verify_file_sha256(base_path, M.BASE_TARGET_SHA256, "v3 base target")
    item_ids = np.asarray(np.load(item_path, allow_pickle=False), dtype=np.int64)
    n = len(item_ids)
    if not np.array_equal(item_ids, np.arange(n, dtype=np.int64)):
        raise ValueError("item_ids.npy is not the contiguous item table")

    frame = pd.read_parquet(train_path)
    last = frame.groupby("user", sort=False).tail(1)
    left: list[int] = []
    right: list[int] = []
    anchor_ids: list[int] = []
    target_ids: list[int] = []
    catalog_set: set[int] = set(int(x) for x in frame["target"].unique())
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("last training row has an empty history")
        catalog_set.update(sequence)
        for a, b in zip(sequence[:-1], sequence[1:]):
            if a != b:
                left.extend([a, b])
                right.extend([b, a])
        anchor_ids.append(sequence[-1])
        target_ids.append(int(target))
    prefix_graph = sp.csr_matrix(
        (np.ones(len(left), dtype=np.int8), (left, right)), shape=(n, n)
    )
    prefix_graph.sum_duplicates()
    prefix_graph.data[:] = 1
    prefix_graph.eliminate_zeros()
    catalog_ids = np.asarray(sorted(catalog_set), dtype=np.int64)
    print(
        f"[build-v10-hyperbolic] nodes={n} prefix_edges={prefix_graph.nnz // 2} "
        f"events={len(anchor_ids)} catalog={len(catalog_ids)} device={device}",
        flush=True,
    )

    t0 = time.time()
    weights = M.motif_edge_weights(prefix_graph)
    print(f"[build-v10-hyperbolic] motif weights {time.time() - t0:.2f}s", flush=True)
    views: list[np.ndarray] = []
    view_valid: list[np.ndarray] = []
    view_stats = {}
    for index, name in enumerate(M.MOTIF_NAMES):
        t0 = time.time()
        operator = M.motif_diffusion(weights[name], second_order=M.SECOND_ORDER)
        coords_view, valid_view = M.truncated_view_coordinates(
            operator, rank=M.VIEW_DIM, seed=M.SEED + index
        )
        print(
            f"[build-v10-hyperbolic] view={name} op_nnz={operator.nnz} "
            f"nonempty={int(valid_view.sum())} svd={time.time() - t0:.1f}s", flush=True
        )
        views.append(coords_view)
        view_valid.append(valid_view)
        view_stats[name] = {
            "operator_nnz": int(operator.nnz),
            "nonempty_rows": int(valid_view.sum()),
            "edge_weight_sum": float(weights[name].sum() / 2.0),
            "view_norm_mean": float(np.linalg.norm(coords_view[valid_view], axis=1).mean()),
        }
    any_valid = np.logical_or.reduce(view_valid)
    print(f"[build-v10-hyperbolic] context_items={int(any_valid.sum())}/{n}", flush=True)

    validation_frame = pd.read_parquet(valid_path)
    validation_anchors: list[int] = []
    validation_targets: list[int] = []
    for history, target in zip(validation_frame["history"], validation_frame["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("validation row has an empty history")
        validation_anchors.append(sequence[-1])
        validation_targets.append(int(target))
    validation_anchors_arr = np.asarray(validation_anchors, dtype=np.int64)
    validation_targets_arr = np.asarray(validation_targets, dtype=np.int64)

    t0 = time.time()
    coords, stats = M.train_hyperbolic_joint_fusion(
        views, view_valid,
        anchor_ids=np.asarray(anchor_ids, dtype=np.int64),
        target_ids=np.asarray(target_ids, dtype=np.int64),
        catalog_ids=catalog_ids,
        epochs=M.FUSION_EPOCHS,
        batch_size=M.FUSION_BATCH_SIZE,
        lr=M.FUSION_LR,
        weight_decay=M.FUSION_WEIGHT_DECAY,
        candidate_weight_decay=M.CANDIDATE_WEIGHT_DECAY,
        seed=M.SEED,
        device=device,
        log_every=50,
        validation_anchor_ids=validation_anchors_arr,
        validation_target_ids=validation_targets_arr,
        validation_anchor_valid=any_valid[validation_anchors_arr],
    )
    print(f"[build-v10-hyperbolic] training wall={time.time() - t0:.1f}s", flush=True)
    coords = np.asarray(coords, dtype=np.float32)
    coords[~any_valid] = 0.0
    if np.any(~np.isfinite(coords)):
        raise RuntimeError("non-finite hyperbolic joint target coordinates")
    valid_norms = np.linalg.norm(coords[any_valid], axis=1)
    if np.any(valid_norms <= 1e-8):
        raise RuntimeError("valid hyperbolic joint target has zero norm")
    if not np.isfinite(stats["final_loss"]) or stats["final_loss"] >= stats["initial_loss"]:
        raise RuntimeError("joint hyperbolic ranking loss did not decrease")

    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": M.SEED,
        "coord_dim": M.COORD_DIM,
        "second_order": M.SECOND_ORDER,
        "fusion_epochs": M.FUSION_EPOCHS,
        "fusion_batch_size": M.FUSION_BATCH_SIZE,
        "event_count": stats["events"],
        "catalog_size": stats["catalog"],
        "target_space": M.TARGET_SPACE,
        "curvature": float(M.CURVATURE),
        "base_target_sha256": M.BASE_TARGET_SHA256,
        "base_target_digest": M.BASE_TARGET_DIGEST,
    }
    digest = M.compute_target_digest(coords, any_valid.astype(np.uint8),
                                     np.arange(n, dtype=np.int64), header)
    np.savez(
        target_path,
        coords=coords.astype(np.float32),
        valid=any_valid.astype(np.uint8),
        item_ids=np.arange(n, dtype=np.int64),
        content_digest=np.array(digest),
        graph_sha256=np.array(M.GRAPH_SHA256),
        train_sha256=np.array(M.TRAIN_SHA256),
        items_sha256=np.array(M.ITEMS_SHA256),
        embedding_sha256=np.array(M.EMBEDDING_SHA256),
        seed=np.array(M.SEED, dtype=np.int64),
        coord_dim=np.array(M.COORD_DIM, dtype=np.int64),
        second_order=np.array(M.SECOND_ORDER, dtype=np.float64),
        fusion_epochs=np.array(M.FUSION_EPOCHS, dtype=np.int64),
        fusion_batch_size=np.array(M.FUSION_BATCH_SIZE, dtype=np.int64),
        event_count=np.array(stats["events"], dtype=np.int64),
        catalog_size=np.array(stats["catalog"], dtype=np.int64),
        target_space=np.array(M.TARGET_SPACE),
        curvature=np.array(M.CURVATURE, dtype=np.float64),
        base_target_sha256=np.array(M.BASE_TARGET_SHA256),
        base_target_digest=np.array(M.BASE_TARGET_DIGEST),
    )
    target_sha = sha256(target_path)
    valid_coords = coords[any_valid].astype(np.float64)
    cov = np.cov(valid_coords, rowvar=False, bias=True)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    eff_rank = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-30))
    mean_vec = valid_coords.mean(axis=0)
    mean_pairwise_cos = float(
        (np.linalg.norm(mean_vec) ** 2) / max(np.mean(np.sum(valid_coords ** 2, axis=1)), 1e-30)
    )
    points = M.expmap0(torch.from_numpy(valid_coords))
    manifold = -points[:, :1].square() + points[:, 1:].square().sum(dim=-1, keepdim=True)
    roundtrip = M.logmap0(points).numpy() - valid_coords
    sample = valid_coords[:min(1000, len(valid_coords))]
    points_sample = M.expmap0(torch.from_numpy(sample))
    distance_sample = M.hyperbolic_distance_matrix(points_sample, points_sample).numpy()
    offdiag = distance_sample[np.triu_indices(len(sample), 1)]
    geometry = {
        "tangent_norm_mean": float(valid_norms.mean()),
        "tangent_norm_median": float(np.median(valid_norms)),
        "tangent_norm_p5": float(np.quantile(valid_norms, 0.05)),
        "tangent_norm_p95": float(np.quantile(valid_norms, 0.95)),
        "tangent_norm_min": float(valid_norms.min()),
        "tangent_norm_max": float(valid_norms.max()),
        "effective_rank": eff_rank,
        "top1_variance_fraction": float(eig[0] / max(eig.sum(), 1e-30)),
        "mean_pairwise_cos": mean_pairwise_cos,
        "hyperboloid_time_mean": float(points[:, 0].mean()),
        "hyperboloid_time_max": float(points[:, 0].max()),
        "hyperboloid_radius_mean": float(valid_norms.mean()),
        "manifold_constraint_max_abs": float((manifold + 1.0).abs().max().item()),
        "logmap_expmap_roundtrip_max_abs": float(np.max(np.abs(roundtrip))),
        "pairwise_distance_sample_size": int(len(sample)),
        "pairwise_distance_mean": float(offdiag.mean()),
        "pairwise_distance_median": float(np.median(offdiag)),
        "pairwise_distance_p95": float(np.quantile(offdiag, 0.95)),
    }
    stats_out = {
        "schema": "genrec.motifgraphsid.hyperbolic_joint_fusion_stats/1",
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": target_sha,
        "content_digest": digest,
        "base_target": {
            "path": str(base_path.relative_to(REPO)),
            "sha256": M.BASE_TARGET_SHA256,
            "content_digest": M.BASE_TARGET_DIGEST,
        },
        "inputs": {
            "graph_sha256": M.GRAPH_SHA256,
            "train_sha256": M.TRAIN_SHA256,
            "items_sha256": M.ITEMS_SHA256,
            "embedding_sha256": M.EMBEDDING_SHA256,
        },
        "nodes": n,
        "prefix_edges": int(prefix_graph.nnz // 2),
        "heldout_events": len(anchor_ids),
        "catalog_size": int(len(catalog_ids)),
        "second_order": M.SECOND_ORDER,
        "views": view_stats,
        "valid_items": int(any_valid.sum()),
        "hyperbolic_ranking": stats,
        "coordinates": geometry,
        "device": str(device),
    }
    stats_path.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(json.dumps({
        "target_sha256": target_sha,
        "content_digest": digest,
        "hyperbolic_ranking": stats,
        "coordinates": geometry,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
