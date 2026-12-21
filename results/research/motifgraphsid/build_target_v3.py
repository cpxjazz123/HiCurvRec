#!/usr/bin/env python3
"""Build the frozen MotifGraphSID v3 target (scale-normalized fusion)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _key, _value in {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "42",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}.items():
    os.environ[_key] = _value

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v3_rq"
sys.path.insert(0, str(TREE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools.research.motif_view_contract import (  # noqa: E402
    load_canonical_motif_views,
    save_npz_deterministic,
)
import motifgraphsid as M  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(HERE))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_path = out_dir / "motifgraphsid_target_v3.npz"
    stats_path = out_dir / "motifgraphsid_target_v3_stats.json"
    if target_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing frozen v3 target without "
            f"--overwrite: {target_path}"
        )
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(M.SEED)
    np.random.seed(M.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    graph_path = REPO / "assets" / "behavior_graph_2018" / "undirected.npz"
    item_path = REPO / "assets" / "behavior_graph_2018" / "item_ids.npy"
    train_path = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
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
        f"[build-v3] nodes={n} prefix_edges={prefix_graph.nnz // 2} "
        f"events={len(anchor_ids)} catalog={len(catalog_ids)} device={device}",
        flush=True,
    )

    t0 = time.time()
    cache_path = (
        REPO / "results" / "research" / "rq2_motif_predictive_value"
        / "rq2_dataset_cache.npz"
    )
    metadata_path = cache_path.with_name("rq2_dataset_metadata.json")
    canonical_views, canonical_valids = load_canonical_motif_views(
        cache_path, metadata_path
    )
    views = [
        np.asarray(canonical_views[name], dtype=np.float32)
        for name in M.MOTIF_NAMES
    ]
    view_valid = [
        np.asarray(canonical_valids[name], dtype=bool)
        for name in M.MOTIF_NAMES
    ]
    view_stats = {}
    for index, name in enumerate(M.MOTIF_NAMES):
        coords = views[index]
        valid = view_valid[index]
        print(
            f"[build-v3] view={name} source=canonical_cache "
            f"nonempty={int(valid.sum())} "
            f"norm_mean={float(np.linalg.norm(coords[valid], axis=1).mean()):.8f}",
            flush=True,
        )
        view_stats[name] = {
            "nonempty_rows": int(valid.sum()),
            "view_norm_mean": float(
                np.linalg.norm(coords[valid], axis=1).mean()
            ),
            "source": "canonical_exact_hash_view_cache",
        }
    any_valid = np.logical_or.reduce(view_valid)
    print(
        f"[build-v3] loaded canonical views in {time.time() - t0:.2f}s",
        flush=True,
    )
    print(f"[build-v3] context_items={int(any_valid.sum())}/{n}", flush=True)

    fusion, candidates, fusion_stats = M.train_view_fusion(
        views, view_valid,
        anchor_ids=np.asarray(anchor_ids, dtype=np.int64),
        target_ids=np.asarray(target_ids, dtype=np.int64),
        catalog_ids=catalog_ids,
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
    }
    digest = M.compute_target_digest(coords, valid.astype(np.uint8),
                                     np.arange(n, dtype=np.int64), header)
    save_npz_deterministic(
        target_path,
        {
            "coords": coords.astype(np.float32),
            "valid": valid.astype(np.uint8),
            "item_ids": np.arange(n, dtype=np.int64),
            "content_digest": np.array(digest),
            "graph_sha256": np.array(M.GRAPH_SHA256),
            "train_sha256": np.array(M.TRAIN_SHA256),
            "items_sha256": np.array(M.ITEMS_SHA256),
            "embedding_sha256": np.array(M.EMBEDDING_SHA256),
            "seed": np.array(M.SEED, dtype=np.int64),
            "coord_dim": np.array(M.COORD_DIM, dtype=np.int64),
            "second_order": np.array(M.SECOND_ORDER, dtype=np.float64),
            "fusion_epochs": np.array(M.FUSION_EPOCHS, dtype=np.int64),
            "fusion_batch_size": np.array(M.FUSION_BATCH_SIZE, dtype=np.int64),
            "event_count": np.array(fusion_stats["events"], dtype=np.int64),
            "catalog_size": np.array(fusion_stats["catalog"], dtype=np.int64),
        },
    )
    target_sha = sha256(target_path)
    valid_coords = coords[valid]
    cov = np.cov(valid_coords, rowvar=False, bias=True)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    eff_rank = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-30))
    stats = {
        "schema": "genrec.motifgraphsid.target_stats/3",
        "target_path": (
            str(target_path.relative_to(REPO))
            if target_path.is_relative_to(REPO)
            else str(target_path)
        ),
        "target_sha256": target_sha,
        "content_digest": digest,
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
