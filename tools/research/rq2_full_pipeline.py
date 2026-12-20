#!/usr/bin/env python3
"""RQ2 full pipeline helpers: build Instruments structural supervision targets."""
from __future__ import annotations

import argparse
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
import torch.nn as nn
import torch.nn.functional as F


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


REPO = repo_root()
V3_TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v3_rq"
sys.path.insert(0, str(V3_TREE))
import motifgraphsid as M  # noqa: E402

OUT_DIR = REPO / "results" / "research" / "rq2_full_pipeline"
TARGET_DIR = OUT_DIR / "targets"
TARGET_GROUPS = ("full_graph", "p4", "k13", "c4", "uniform_fusion")
ALL_GROUPS = (
    "tiger",
    "full_graph",
    "p4",
    "k13",
    "c4",
    "uniform_fusion",
    "task_fusion",
)
GROUP_LABELS = {
    "tiger": "TIGER（无结构监督）",
    "full_graph": "完整共购图",
    "p4": "四节点链 P4",
    "k13": "三叶星形 K1,3",
    "c4": "无弦四环 C4",
    "uniform_fusion": "多模体均匀融合",
    "task_fusion": "多模体任务导向融合",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def train_view_fusion_generic(
    views,
    valid,
    *,
    anchor_ids,
    target_ids,
    catalog_ids,
    epochs=M.FUSION_EPOCHS,
    batch_size=M.FUSION_BATCH_SIZE,
    lr=M.FUSION_LR,
    weight_decay=M.FUSION_WEIGHT_DECAY,
    seed=M.SEED,
    device="cuda:0",
    log_every=10,
    uniform_attention: bool = False,
    log_prefix: str = "rq2-target",
):
    """Same as v3 ``train_view_fusion`` with arbitrary view count and optional uniform attention."""
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = M.ViewFusion(
        num_views=len(views), view_dim=M.VIEW_DIM, fusion_dim=M.FUSION_DIM
    ).to(device_obj)
    if uniform_attention:
        for scorer in fusion.scorers:
            nn.init.zeros_(scorer.weight)
            nn.init.zeros_(scorer.bias)
            for parameter in scorer.parameters():
                parameter.requires_grad_(False)
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray(
        [bool(valid_cpu[int(a)]) and int(t) in catalog_index
         for a, t in zip(anchor_ids, target_ids)]
    )
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = [p for p in fusion.parameters() if p.requires_grad]
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(M.CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            query = fused_all[batch_anchor]
            logits = query @ candidates.weight.t()
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite uniform fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(
                f"[{log_prefix}] epoch={epoch} loss={mean_loss:.6f}",
                flush=True,
            )
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                query = fused_all[anchor_t[chunk]]
                logits = query @ candidates.weight.t()
                hits = (
                    torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                    == target_t[chunk].unsqueeze(1)
                ).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(M.VIEW_NORMALIZE),
        "fuse_normalize": bool(M.FUSE_NORMALIZE),
        "candidate_weight_decay": float(M.CANDIDATE_WEIGHT_DECAY),
        "uniform_attention": bool(uniform_attention),
        "attention_scorers_frozen": bool(uniform_attention),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def build_targets(device_name: str) -> dict:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(M.SEED)
    np.random.seed(M.SEED)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but not available")
    train_path = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
    item_path = REPO / "assets" / "behavior_graph_2018" / "item_ids.npy"
    graph_path = REPO / "assets" / "behavior_graph_2018" / "undirected.npz"
    embedding_path = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    M.verify_file_sha256(graph_path, M.GRAPH_SHA256, "graph")
    M.verify_file_sha256(item_path, M.ITEMS_SHA256, "item_ids")
    M.verify_file_sha256(train_path, M.TRAIN_SHA256, "train.parquet")
    M.verify_file_sha256(embedding_path, M.EMBEDDING_SHA256, "stage1 embeddings")
    item_ids = np.asarray(np.load(item_path, allow_pickle=False), dtype=np.int64)
    n = len(item_ids)
    if not np.array_equal(item_ids, np.arange(n, dtype=np.int64)):
        raise ValueError("item_ids.npy is not contiguous")
    frame = pd.read_parquet(train_path)
    last = frame.groupby("user", sort=False).tail(1)
    left = []
    right = []
    anchor_ids = []
    target_ids = []
    catalog_set = set(int(x) for x in frame["target"].unique())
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
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    print(
        f"[rq2-targets] nodes={n} prefix_edges={prefix_graph.nnz // 2} "
        f"events={len(anchor_ids)} catalog={len(catalog_ids)} device={device}",
        flush=True,
    )
    t0 = time.time()
    views = {}
    valids = {}
    view_stats = {}
    lightweight_cache = (
        REPO / "results" / "research" / "rq2_motif_predictive_value" / "rq2_dataset_cache.npz"
    )
    if lightweight_cache.is_file():
        cached = dict(np.load(lightweight_cache, allow_pickle=False))
        names = {"P4": "p4", "K1,3": "k13", "C4": "c4", "full_graph": "full"}
        for name, key in names.items():
            coords = np.asarray(cached[f"view_{key}"], dtype=np.float32)
            valid = np.asarray(cached[f"valid_{key}"], dtype=bool)
            if coords.shape != (n, M.VIEW_DIM) or valid.shape != (n,):
                raise ValueError(f"cached RQ2 view shape mismatch for {name}")
            views[name] = coords
            valids[name] = valid
            view_stats[name] = {
                "nonempty_rows": int(valid.sum()),
                "view_norm_mean": float(np.linalg.norm(coords[valid], axis=1).mean()),
                "source": "shared_rq2_view_cache",
            }
        print(f"[rq2-targets] loaded shared view cache in {time.time() - t0:.2f}s", flush=True)
    else:
        weights = M.motif_edge_weights(prefix_graph)
        print(f"[rq2-targets] motif weights {time.time() - t0:.2f}s", flush=True)
        for index, name in enumerate(M.MOTIF_NAMES):
            t1 = time.time()
            operator = M.motif_diffusion(weights[name], second_order=M.SECOND_ORDER)
            coords, valid = M.truncated_view_coordinates(
                operator, rank=M.VIEW_DIM, seed=M.SEED + index
            )
            print(
                f"[rq2-targets] motif={name} op_nnz={operator.nnz} valid={int(valid.sum())} "
                f"svd={time.time() - t1:.1f}s",
                flush=True,
            )
            views[name] = coords
            valids[name] = valid
            view_stats[name] = {
                "operator_nnz": int(operator.nnz),
                "nonempty_rows": int(valid.sum()),
                "edge_weight_sum": float(weights[name].sum() / 2.0),
                "view_norm_mean": float(np.linalg.norm(coords[valid], axis=1).mean()),
            }
        t1 = time.time()
        full_operator = M.motif_diffusion(prefix_graph, second_order=M.SECOND_ORDER)
        full_coords, full_valid = M.truncated_view_coordinates(
            full_operator, rank=M.VIEW_DIM, seed=M.SEED
        )
        print(
            f"[rq2-targets] full_graph op_nnz={full_operator.nnz} valid={int(full_valid.sum())} "
            f"svd={time.time() - t1:.1f}s",
            flush=True,
        )
        views["full_graph"] = full_coords
        valids["full_graph"] = full_valid
        view_stats["full_graph"] = {
            "operator_nnz": int(full_operator.nnz),
            "nonempty_rows": int(full_valid.sum()),
            "view_norm_mean": float(np.linalg.norm(full_coords[full_valid], axis=1).mean()),
            "source": "prefix_graph binary co-purchase adjacency",
        }

    records = {}
    for group in TARGET_GROUPS:
        if group == "uniform_fusion":
            group_views = [views["P4"], views["K1,3"], views["C4"]]
            group_valids = [valids["P4"], valids["K1,3"], valids["C4"]]
            group_view_names = ["P4", "K1,3", "C4"]
        else:
            view_key = {
                "full_graph": "full_graph",
                "p4": "P4",
                "k13": "K1,3",
                "c4": "C4",
            }[group]
            group_views = [views[view_key]]
            group_valids = [valids[view_key]]
            group_view_names = [view_key]
        fusion, candidates, fusion_stats = train_view_fusion_generic(
            group_views,
            group_valids,
            anchor_ids=anchor_ids,
            target_ids=target_ids,
            catalog_ids=catalog_ids,
            epochs=M.FUSION_EPOCHS,
            batch_size=M.FUSION_BATCH_SIZE,
            lr=M.FUSION_LR,
            weight_decay=M.FUSION_WEIGHT_DECAY,
            seed=M.SEED,
            device=device,
            log_every=50,
            uniform_attention=(group == "uniform_fusion"),
            log_prefix=f"rq2-target:{group}",
        )
        view_names = group_view_names
        if not np.isfinite(fusion_stats["final_loss"]) or fusion_stats["final_loss"] >= fusion_stats["initial_loss"]:
            raise RuntimeError(f"fusion ranking loss did not decrease for {group}")
        with torch.no_grad():
            views_t = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in group_views]
            valids_t = [torch.as_tensor(v, dtype=torch.bool, device=device) for v in group_valids]
            fused, item_valid = fusion(views_t, valids_t)
            coords = fused.detach().cpu().numpy().astype(np.float32)
            valid = item_valid.detach().cpu().numpy().astype(bool)
        coords[~valid] = 0.0
        if np.any(~np.isfinite(coords)):
            raise RuntimeError(f"non-finite fused coordinates for {group}")
        valid_norms = np.linalg.norm(coords[valid], axis=1)
        if np.any(valid_norms <= 1e-12):
            raise RuntimeError(f"zero-norm fused coordinate for {group}")
        if not np.allclose(valid_norms, 1.0, atol=1e-5, rtol=0.0):
            raise RuntimeError(f"non-unit fused coordinates for {group}")
        if group != "uniform_fusion" and not np.array_equal(
            valid,
            valids[
                {"full_graph": "full_graph", "p4": "P4", "k13": "K1,3", "c4": "C4"}[
                    group
                ]
            ],
        ):
            raise RuntimeError(f"fusion validity disagrees with view coverage for {group}")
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
        digest = M.compute_target_digest(
            coords, valid.astype(np.uint8), np.arange(n, dtype=np.int64), header
        )
        target_slug = "full" if group == "full_graph" else group
        target_path = TARGET_DIR / f"motifgraphsid_target_rq2_{target_slug}.npz"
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
        )
        target_sha = sha256(target_path)
        valid_coords = coords[valid]
        cov = np.cov(valid_coords, rowvar=False, bias=True)
        eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
        eff_rank = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-30))
        stats = {
            "schema": "genrec.rq2_full_pipeline.target_stats/1",
            "group": group,
            "label": GROUP_LABELS[group],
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
            "prefix_edges": int(prefix_graph.nnz // 2),
            "catalog_size": int(len(catalog_ids)),
            "heldout_events": int(len(anchor_ids)),
            "second_order": float(M.SECOND_ORDER),
            "views": {name: view_stats[name] for name in view_names},
            "context_items": int(valid.sum()),
            "coverage": float(valid.mean()),
            "fusion": fusion_stats,
            "coordinates": {
                "norm_mean": float(np.linalg.norm(valid_coords, axis=1).mean()),
                "norm_min": float(np.linalg.norm(valid_coords, axis=1).min()),
                "norm_max": float(np.linalg.norm(valid_coords, axis=1).max()),
                "mean_pairwise_cos": float(
                    np.linalg.norm(valid_coords.mean(axis=0)) ** 2
                    / max(np.mean(np.linalg.norm(valid_coords, axis=1) ** 2), 1e-30)
                ),
                "effective_rank": eff_rank,
                "top1_variance_fraction": float(eig[0] / max(eig.sum(), 1e-30)),
            },
            "device": str(device),
        }
        stats_path = TARGET_DIR / f"motifgraphsid_target_rq2_{group}_stats.json"
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
        records[group] = stats
        print(
            f"[rq2-targets] {group} target_sha={target_sha} coverage={valid.mean():.6f} "
            f"events={fusion_stats['events']} dropped={fusion_stats['dropped_events']} "
            f"final_loss={fusion_stats['final_loss']:.6f}",
            flush=True,
        )
    manifest = {
        "schema": "genrec.rq2_full_pipeline.targets/1",
        "groups": records,
        "task_fusion_reuses_existing_v3_target": str(
            (REPO / "results/research/motifgraphsid/motifgraphsid_target_v3.npz").relative_to(REPO)
        ),
    }
    (TARGET_DIR / "targets_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.targets:
        build_targets(args.device)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
