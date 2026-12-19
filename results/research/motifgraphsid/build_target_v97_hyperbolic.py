#!/usr/bin/env python3
"""Build the frozen MotifGraphSID v97 attention-weighted hyperbolic logit-consensus prototype-support Lorentz-to-Lorentz consistency hyperbolic fusion target."""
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
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v97_hyperbolic_rq"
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
    target_path = HERE / "motifgraphsid_target_v97_hyperbolic.npz"
    stats_path = HERE / "motifgraphsid_target_v97_hyperbolic_stats.json"

    graph_path = REPO / "assets" / "behavior_graph_2018" / "undirected.npz"
    item_path = REPO / "assets" / "behavior_graph_2018" / "item_ids.npy"
    train_path = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
    valid_path = REPO / "results" / "stage0_build_parquet_2018" / "valid.parquet"
    embedding_path = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    M.verify_file_sha256(graph_path, M.GRAPH_SHA256, "graph")
    M.verify_file_sha256(item_path, M.ITEMS_SHA256, "item_ids")
    M.verify_file_sha256(train_path, M.TRAIN_SHA256, "train.parquet")
    M.verify_file_sha256(embedding_path, M.EMBEDDING_SHA256, "stage1 embeddings")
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
        f"[build-v97] nodes={n} prefix_edges={prefix_graph.nnz // 2} "
        f"events={len(anchor_ids)} catalog={len(catalog_ids)} device={device}",
        flush=True,
    )

    t0 = time.time()
    weights = M.motif_edge_weights(prefix_graph)
    print(f"[build-v3] motif weights {time.time() - t0:.2f}s", flush=True)
    views: list[np.ndarray] = []
    view_valid: list[np.ndarray] = []
    view_stats = {}
    for index, name in enumerate(M.MOTIF_NAMES):
        t0 = time.time()
        operator = M.motif_diffusion(weights[name], second_order=M.SECOND_ORDER)
        t0 = time.time()
        coords, valid = M.truncated_view_coordinates(operator, rank=M.VIEW_DIM, seed=M.SEED + index)
        print(
            f"[build-v3] view={name} op_nnz={operator.nnz} nonempty={int(valid.sum())} "
            f"svd={time.time() - t0:.1f}s", flush=True
        )
        views.append(coords)
        view_valid.append(valid)
        view_stats[name] = {
            "operator_nnz": int(operator.nnz),
            "nonempty_rows": int(valid.sum()),
            "edge_weight_sum": float(weights[name].sum() / 2.0),
            "view_norm_mean": float(np.linalg.norm(coords[valid], axis=1).mean()),
        }
    any_valid = np.logical_or.reduce(view_valid)
    print(f"[build-v97] context_items={int(any_valid.sum())}/{n}", flush=True)
    valid_catalog_ids = np.where(any_valid)[0].astype(np.int64)

    fusion, candidates, fusion_stats = M.train_attention_weighted_logit_consensus_prototype_support_lorentz_to_lorentz_consistency_dual_geometry_view_fusion(
        views, view_valid,
        anchor_ids=np.asarray(anchor_ids, dtype=np.int64),
        target_ids=np.asarray(target_ids, dtype=np.int64),
        full_catalog_ids=catalog_ids,
        prototype_catalog_ids=valid_catalog_ids,
        epochs=M.FUSION_EPOCHS,
        batch_size=M.FUSION_BATCH_SIZE,
        lr=M.FUSION_LR,
        weight_decay=M.FUSION_WEIGHT_DECAY,
        seed=M.SEED,
        device=device,
        log_every=10,
    )
    if not np.isfinite(fusion_stats["final_loss"]) or fusion_stats["final_loss"] >= fusion_stats["initial_loss"]:
        raise RuntimeError("fusion ranking loss did not decrease")
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool, device=device) for v in view_valid]
        fused, item_valid = fusion(views_t, valid_t)
        coords = fused.detach().cpu().numpy().astype(np.float32)
        valid = item_valid.detach().cpu().numpy().astype(bool)
    coords[~valid] = 0.0
    if np.any(~np.isfinite(coords)):
        raise RuntimeError("non-finite fused coordinates")
    valid_norms = np.linalg.norm(coords[valid], axis=1)
    if np.any(valid_norms <= 1e-12):
        raise RuntimeError("valid fused coordinate has zero norm")
    if not np.allclose(valid_norms, 1.0, atol=1e-5, rtol=0.0):
        raise RuntimeError("valid fused coordinates are not unit norm")
    if not np.array_equal(valid, any_valid):
        raise RuntimeError("fusion output validity disagrees with view coverage")
    valid_frame = pd.read_parquet(valid_path)
    val_anchors: list[int] = []
    val_targets: list[int] = []
    for history, target in zip(valid_frame["history"], valid_frame["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("validation row has an empty history")
        val_anchors.append(sequence[-1])
        val_targets.append(int(target))
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    val_keep = np.asarray([
        bool(valid[int(a)]) and int(t) in catalog_index
        for a, t in zip(val_anchors, val_targets)
    ])
    v_a_np = np.asarray(val_anchors, dtype=np.int64)[val_keep]
    v_t_np = np.asarray([catalog_index[int(t)] for t in np.asarray(val_targets, dtype=np.int64)[val_keep]], dtype=np.int64)
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool, device=device) for v in view_valid]
        fused, item_valid = fusion(views_t, valid_t)
        v_a = torch.as_tensor(v_a_np, dtype=torch.long, device=device)
        v_t = torch.as_tensor(v_t_np, dtype=torch.long, device=device)
        v_logits = M.v3_faithful_euclidean_logits(fused[v_a], candidates.weight)
        v_hits = {}
        for k in (1, 5, 10):
            top = torch.topk(v_logits, k=min(k, v_logits.shape[1]), dim=1).indices
            v_hits[k] = int((top == v_t.unsqueeze(1)).any(dim=1).sum().item())
    fusion_stats["validation_events"] = int(len(v_a))
    for k in (1, 5, 10):
        fusion_stats[f"outer_validation_top{k}"] = v_hits[k] / max(len(v_a), 1)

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
        "event_count": fusion_stats["events"],
        "catalog_size": fusion_stats["catalog"],
        "target_space": M.TARGET_SPACE,
        "curvature": float(M.CURVATURE),
        "base_target_sha256": M.BASE_TARGET_SHA256,
        "base_target_digest": M.BASE_TARGET_DIGEST,
    }
    digest = M.compute_target_digest(coords, valid.astype(np.uint8),
                                     np.arange(n, dtype=np.int64), header)
    np.savez(
        target_path,
        coords=coords.astype(np.float32),
        valid=valid.astype(np.uint8),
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
        event_count=np.array(fusion_stats["events"], dtype=np.int64),
        catalog_size=np.array(fusion_stats["catalog"], dtype=np.int64),
        target_space=np.array(M.TARGET_SPACE),
        curvature=np.array(M.CURVATURE, dtype=np.float64),
        base_target_sha256=np.array(M.BASE_TARGET_SHA256),
        base_target_digest=np.array(M.BASE_TARGET_DIGEST),
    )
    target_sha = sha256(target_path)
    valid_coords = coords[valid]
    cov = np.cov(valid_coords, rowvar=False, bias=True)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    eff_rank = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-30))
    stats = {
        "schema": "genrec.motifgraphsid.hyperbolic_view_fusion_v97_attention_weighted_logit_consensus_prototype_support_lorentz_to_lorentz_consistency_dual_geometry_target_stats/1",
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": target_sha,
        "content_digest": digest,
        "base_target": {
            "path": "results/research/motifgraphsid/motifgraphsid_target_v3.npz",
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
        "catalog_size": int(len(catalog_ids)),
        "heldout_events": len(anchor_ids),
        "second_order": M.SECOND_ORDER,
        "views": view_stats,
        "context_items": int(valid.sum()),
        "target_space": M.TARGET_SPACE,
        "curvature": float(M.CURVATURE),
        "fusion": fusion_stats,
        "coordinates": {
            "norm_mean": float(np.linalg.norm(valid_coords, axis=1).mean()),
            "norm_min": float(np.linalg.norm(valid_coords, axis=1).min()),
            "norm_max": float(np.linalg.norm(valid_coords, axis=1).max()),
            "mean_pairwise_cos": float(np.linalg.norm(valid_coords.mean(axis=0)) ** 2 / max(np.mean(np.linalg.norm(valid_coords, axis=1) ** 2), 1e-30)),
            "effective_rank": eff_rank,
            "top1_variance_fraction": float(eig[0] / max(eig.sum(), 1e-30)),
        },
        "device": str(device),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"target_sha256": target_sha, "content_digest": digest,
                      "fusion": fusion_stats, "coordinates": stats["coordinates"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
