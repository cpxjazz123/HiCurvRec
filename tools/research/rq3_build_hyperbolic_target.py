#!/usr/bin/env python3
"""Build the RQ3 controlled hyperbolic structural target.

Uses the exact v3 motif views, ViewFusion architecture, events, catalog,
seed and full-catalog next-item cross-entropy.  The only training-geometry
change is that ranking logits are negative Lorentz hyperboloid distances
between exp_0(query) and exp_0(candidate) instead of Euclidean dot products.
Because d_L(x,x)=0 always, the self-candidate column is masked to -1e9 in the
loss (standard next-item ranking exclusion), exactly as in the frozen v3
hyperbolic fusion convention.  The target coordinates are the origin-tangent
vectors log_0(exp_0(fused_anchor)), i.e. the vectors consumed by RQ-VAE.
"""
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
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for candidate in (HERE, *HERE.parents):
    if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
        REPO = candidate
        break
else:
    raise FileNotFoundError("repository root not found")
V3_TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v3_rq"
sys.path.insert(0, str(V3_TREE))
import motifgraphsid as M  # noqa: E402

sys.path.insert(0, str(REPO))
from tools.research.rq3_hyperbolic_geometry import (  # noqa: E402
    expmap0,
    hyperbolic_ranking_logits,
    logmap0,
    lorentz_distance_tangent_matrix,
)

OUT_DIR = REPO / "results" / "research" / "rq3_hyperbolic"
TARGET_PATH = OUT_DIR / "rq3_hyperbolic_target.npz"
STATS_PATH = OUT_DIR / "rq3_hyperbolic_target_stats.json"
CACHE_PATH = (
    REPO
    / "results"
    / "research"
    / "rq2_motif_predictive_value"
    / "rq2_dataset_cache.npz"
)
TRAIN_PATH = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
VALID_PATH = REPO / "results" / "stage0_build_parquet_2018" / "valid.parquet"
CURVATURE = 1.0
NO_SELF_LOGIT = -1.0e9


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cached_views():
    with np.load(CACHE_PATH, allow_pickle=False) as cached:
        views = {
            "P4": np.asarray(cached["view_p4"], dtype=np.float32),
            "K1,3": np.asarray(cached["view_k13"], dtype=np.float32),
            "C4": np.asarray(cached["view_c4"], dtype=np.float32),
        }
        valids = {
            "P4": np.asarray(cached["valid_p4"], dtype=bool),
            "K1,3": np.asarray(cached["valid_k13"], dtype=bool),
            "C4": np.asarray(cached["valid_c4"], dtype=bool),
        }
    v3_stats = json.loads(
        (REPO / "results/research/motifgraphsid/motifgraphsid_target_v3_stats.json")
        .read_text(encoding="utf-8")
    )
    for name in M.MOTIF_NAMES:
        expected = float(v3_stats["views"][name]["view_norm_mean"])
        actual = float(np.linalg.norm(views[name][valids[name]], axis=1).mean())
        if not np.isclose(actual, expected, atol=1e-9, rtol=0.0):
            raise RuntimeError(f"cached view {name} disagrees with frozen v3 target stats")
        if int(valids[name].sum()) != int(v3_stats["views"][name]["nonempty_rows"]):
            raise RuntimeError(f"cached view {name} validity count disagrees with v3")
    return views, valids


def train_events():
    frame = pd.read_parquet(TRAIN_PATH)
    last = frame.groupby("user", sort=False).tail(1)
    anchor_ids = []
    target_ids = []
    catalog_set = set(int(x) for x in frame["target"].unique())
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("last training row has an empty history")
        catalog_set.update(sequence)
        anchor_ids.append(sequence[-1])
        target_ids.append(int(target))
    return (
        np.asarray(anchor_ids, dtype=np.int64),
        np.asarray(target_ids, dtype=np.int64),
        np.asarray(sorted(catalog_set), dtype=np.int64),
    )


def validation_events(catalog_ids: np.ndarray):
    frame = pd.read_parquet(VALID_PATH)
    catalog_set = set(int(x) for x in catalog_ids)
    anchors = []
    targets = []
    for history, target in zip(frame["history"], frame["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            continue
        anchor = sequence[-1]
        target = int(target)
        if anchor in catalog_set and target in catalog_set:
            anchors.append(anchor)
            targets.append(target)
    return np.asarray(anchors, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def train_controlled_hyperbolic_fusion(
    views,
    valids,
    *,
    anchor_ids,
    target_ids,
    catalog_ids,
    device: torch.device,
    epochs: int = M.FUSION_EPOCHS,
    batch_size: int = M.FUSION_BATCH_SIZE,
    lr: float = M.FUSION_LR,
    weight_decay: float = M.FUSION_WEIGHT_DECAY,
    seed: int = M.SEED,
    log_every: int = 10,
):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    views_t = [torch.as_tensor(v, dtype=torch.float32, device=device)
               for v in (views["P4"], views["K1,3"], views["C4"])]
    valid_t = [torch.as_tensor(v, dtype=torch.bool, device=device)
               for v in (valids["P4"], valids["K1,3"], valids["C4"])]
    fusion = M.ViewFusion().to(device)
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in catalog_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)[keep]
    target_ids = np.asarray(target_ids, dtype=np.int64)[keep]
    if len(anchor_ids) == 0:
        raise RuntimeError("no held-out event has a valid fusion view")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device)
    candidates = nn.Embedding(len(catalog_ids), fusion.fusion_dim).to(device)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(M.CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            query = fused_all[batch_anchor]
            logits = hyperbolic_ranking_logits(
                query, candidates.weight,
                curvature=CURVATURE,
                self_logit=NO_SELF_LOGIT,
                anchor_item_ids=batch_anchor,
                candidate_item_ids=catalog_t,
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic ranking loss at epoch {epoch}")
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
                f"[rq3-hyperbolic-fusion] epoch={epoch} loss={mean_loss:.6f}",
                flush=True,
            )
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            hits_total = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = hyperbolic_ranking_logits(
                    fused_all[anchor_t[chunk]], candidates.weight,
                    curvature=CURVATURE,
                    self_logit=NO_SELF_LOGIT,
                    anchor_item_ids=anchor_t[chunk],
                    candidate_item_ids=catalog_t,
                )
                hits = (
                    torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                    == target_t[chunk].unsqueeze(1)
                ).any(dim=1)
                hits_total += int(hits.sum().item())
            accuracies[f"top{k}"] = hits_total / float(event_count)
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
        "candidate_table": True,
        "candidate_norm_normalization": False,
        "self_exclusion": True,
        "self_logit": float(NO_SELF_LOGIT),
        "geometry": "lorentz_hyperboloid_negative_distance",
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats, fused_all, item_valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(M.SEED)
    np.random.seed(M.SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    views, valids = load_cached_views()
    anchor_ids, target_ids, catalog_ids = train_events()
    print(
        f"[rq3-target] nodes={views['P4'].shape[0]} events={len(anchor_ids)} "
        f"catalog={len(catalog_ids)} device={device}",
        flush=True,
    )
    fusion, candidates, fusion_stats, fused_all, item_valid = (
        train_controlled_hyperbolic_fusion(
            views, valids,
            anchor_ids=anchor_ids,
            target_ids=target_ids,
            catalog_ids=catalog_ids,
            device=device,
            log_every=10,
        )
    )
    if not np.isfinite(fusion_stats["final_loss"]) or (
        fusion_stats["final_loss"] >= fusion_stats["initial_loss"]
    ):
        raise RuntimeError("hyperbolic fusion ranking loss did not decrease")
    if not np.isfinite(fusion_stats["final_loss"]):
        raise RuntimeError("non-finite final loss")

    # The fused anchor is a unit tangent direction.  Explicitly round-trip it
    # through exp_0/log_0 to verify the tangent representation used for SID
    # supervision and record the hyperboloid constraint residual.
    fused_fp32 = fused_all.detach().cpu().numpy().astype(np.float32)
    valid = item_valid.detach().cpu().numpy().astype(bool)
    fused_unit = torch.from_numpy(fused_fp32).to(torch.float64)
    hyperboloid_points = expmap0(fused_unit)
    tangent = logmap0(hyperboloid_points).to(torch.float32).numpy()
    tangent[~valid] = 0.0
    if np.any(~np.isfinite(tangent)):
        raise RuntimeError("non-finite hyperbolic tangent target")
    roundtrip_max_abs = float(np.max(np.abs(tangent[valid] - fused_fp32[valid])))
    tangent_norms = np.linalg.norm(tangent[valid], axis=1)
    if tangent_norms.min() <= 1e-12:
        raise RuntimeError("zero-norm hyperbolic tangent")
    if not np.allclose(tangent_norms, 1.0, atol=1e-5, rtol=0.0):
        raise RuntimeError("hyperbolic tangent coordinates are not unit norm")
    minkowski = -(
        hyperboloid_points[:, 0] ** 2
    ) + (hyperboloid_points[:, 1:] ** 2).sum(dim=-1)
    constraint_max_abs = float((minkowski + 1.0).abs().max().item())

    embedding_path = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    M.verify_file_sha256(
        REPO / "results/stage0_build_parquet_2018/train.parquet",
        M.TRAIN_SHA256,
        "train.parquet",
    )
    M.verify_file_sha256(
        REPO / "assets/behavior_graph_2018/undirected.npz",
        M.GRAPH_SHA256,
        "behavior graph",
    )
    M.verify_file_sha256(
        REPO / "assets/behavior_graph_2018/item_ids.npy",
        M.ITEMS_SHA256,
        "item_ids",
    )
    M.verify_file_sha256(embedding_path, M.EMBEDDING_SHA256, "stage1 embeddings")

    # Validation diagnostic under the same hyperbolic logits (not used to tune
    # any hyperparameter; this is an outer split sanity check).
    val_anchor_ids, val_target_ids = validation_events(catalog_ids)
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    val_target_index = np.asarray(
        [catalog_index[int(t)] for t in val_target_ids], dtype=np.int64
    )
    val_anchor_t = torch.as_tensor(val_anchor_ids, dtype=torch.long, device=device)
    val_target_t = torch.as_tensor(val_target_index, dtype=torch.long, device=device)
    val_catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device)
    fusion.eval()
    val_hits = {k: 0 for k in (1, 5, 10)}
    with torch.no_grad():
        for start in range(0, len(val_anchor_ids), 2048):
            chunk = slice(start, min(start + 2048, len(val_anchor_ids)))
            logits = hyperbolic_ranking_logits(
                fused_all[val_anchor_t[chunk]], candidates.weight,
                curvature=CURVATURE,
                self_logit=NO_SELF_LOGIT,
                anchor_item_ids=val_anchor_t[chunk],
                candidate_item_ids=val_catalog_t,
            )
            for k in (1, 5, 10):
                top = torch.topk(logits, k=k, dim=1).indices
                val_hits[k] += int(
                    (top == val_target_t[chunk].unsqueeze(1)).any(dim=1).sum().item()
                )
    fusion_stats["validation_events"] = int(len(val_anchor_ids))
    for k in (1, 5, 10):
        fusion_stats[f"outer_validation_top{k}"] = val_hits[k] / max(len(val_anchor_ids), 1)

    n = tangent.shape[0]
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
        tangent, valid.astype(np.uint8), np.arange(n, dtype=np.int64), header
    )
    np.savez(
        TARGET_PATH,
        coords=tangent.astype(np.float32),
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
        curvature=np.array(CURVATURE, dtype=np.float64),
        target_space=np.array("hyperbolic_tangent"),
    )
    target_sha = sha256(TARGET_PATH)
    valid_tangent = tangent[valid]
    covariance = np.cov(valid_tangent, rowvar=False, bias=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
    effective_rank = float(
        (eigenvalues.sum() ** 2) / max((eigenvalues ** 2).sum(), 1e-30)
    )
    stats = {
        "schema": "genrec.rq3.hyperbolic_target_stats/1",
        "target_path": str(TARGET_PATH.relative_to(REPO)),
        "target_sha256": target_sha,
        "content_digest": digest,
        "inputs": header | {"nodes": int(n)},
        "protocol": {
            "dataset": "Amazon_2018_Instruments",
            "model": "v3 ViewFusion + Lorentz hyperboloid negative-distance full-catalog CE",
            "curvature": float(CURVATURE),
            "self_exclusion": True,
            "candidate_norm_normalization": False,
            "view_cache": str(CACHE_PATH.relative_to(REPO)),
            "view_cache_note": "cached views verified equal to frozen v3 view norm means and nonempty counts",
            "events": int(fusion_stats["events"]),
            "coverage": float(valid.mean()),
        },
        "fusion": fusion_stats,
        "coordinates": {
            "norm_mean": float(tangent_norms.mean()),
            "norm_min": float(tangent_norms.min()),
            "norm_max": float(tangent_norms.max()),
            "mean_pairwise_cos": float(
                np.linalg.norm(valid_tangent.mean(axis=0)) ** 2
                / max(np.mean(np.linalg.norm(valid_tangent, axis=1) ** 2), 1e-30)
            ),
            "effective_rank": effective_rank,
            "top1_variance_fraction": float(
                eigenvalues[0] / max(eigenvalues.sum(), 1e-30)
            ),
            "roundtrip_logmap_expmap_max_abs": roundtrip_max_abs,
            "hyperboloid_constraint_max_abs": constraint_max_abs,
        },
        "device": str(device),
    }
    STATS_PATH.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "target_sha256": target_sha,
        "content_digest": digest,
        "fusion": {k: fusion_stats[k] for k in (
            "events", "dropped_events", "catalog", "initial_loss", "final_loss",
            "training_top1", "training_top5", "training_top10",
            "validation_events", "outer_validation_top1", "outer_validation_top5",
            "outer_validation_top10",
        )},
        "coordinates": stats["coordinates"],
        "target_path": str(TARGET_PATH),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
