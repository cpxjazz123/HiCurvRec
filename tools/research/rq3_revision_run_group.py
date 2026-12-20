#!/usr/bin/env python3
"""Train one revised RQ3 motif-fusion control group.

Groups:
  A = Euclidean + unit-norm fused vectors
  B = Euclidean + free radial norm (smoothly capped at MAX_NORM)
  C = Lorentz hyperbolic + unit-norm fused vectors
  D = Lorentz hyperbolic + free radial norm (smoothly capped at MAX_NORM)

All groups share the v3 motif views, ViewFusion attention/projection
architecture, events, catalog, optimizer, seed, epochs and batch size.  Groups
B/C/D additionally receive a deterministic training-split-only temperature
so their initial ranking logit standard deviation matches group A.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.research.rq3_hyperbolic_geometry import expmap0, logmap0
from tools.research.rq3_revision_geometry import (
    ControlledViewFusion,
    DEFAULT_MAX_NORM,
    M,
    REPO,
    V3_TREE,
    curvature_distance,
)

OUT_DIR = REPO / "results/research/rq3_revision"
TARGET_DIR = OUT_DIR / "targets"
CACHE_PATH = (
    REPO / "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
)
TRAIN_PATH = REPO / "results/stage0_build_parquet_2018/train.parquet"
VALID_PATH = REPO / "results/stage0_build_parquet_2018/valid.parquet"
NO_SELF_LOGIT = -1.0e9
CALIBRATION_ANCHORS = 512
GROUP_SPECS = {
    "A": {"space": "euclidean", "fuse_normalize": True,
          "label": "A: Euclidean + unit norm"},
    "B": {"space": "euclidean", "fuse_normalize": False,
          "label": "B: Euclidean + free norm"},
    "C": {"space": "hyperbolic", "fuse_normalize": True,
          "label": "C: Hyperbolic + unit norm"},
    "D": {"space": "hyperbolic", "fuse_normalize": False,
          "label": "D: Hyperbolic + free norm"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_views():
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
    # Verify cached views retain the frozen v3 view means and coverage.
    v3_stats = json.loads(
        (REPO / "results/research/motifgraphsid/motifgraphsid_target_v3_stats.json")
        .read_text(encoding="utf-8")
    )
    for name in M.MOTIF_NAMES:
        expected = float(v3_stats["views"][name]["view_norm_mean"])
        actual = float(np.linalg.norm(views[name][valids[name]], axis=1).mean())
        if not np.isclose(actual, expected, atol=1e-9, rtol=0.0):
            raise RuntimeError(f"cached view {name} differs from v3 stats")
    return views, valids


def train_and_valid_events():
    frame = pd.read_parquet(TRAIN_PATH)
    last = frame.groupby("user", sort=False).tail(1)
    catalog_set = set(int(x) for x in frame["target"].unique())
    anchors = []
    targets = []
    for history, target in zip(last["history"], last["target"]):
        seq = [int(x) for x in history]
        catalog_set.update(seq)
        anchors.append(seq[-1])
        targets.append(int(target))
    valid = pd.read_parquet(VALID_PATH)
    val_anchors = []
    val_targets = []
    for history, target in zip(valid["history"], valid["target"]):
        seq = [int(x) for x in history]
        if seq:
            val_anchors.append(seq[-1])
            val_targets.append(int(target))
    return (
        np.asarray(anchors, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        np.asarray(val_anchors, dtype=np.int64),
        np.asarray(val_targets, dtype=np.int64),
        np.asarray(sorted(catalog_set), dtype=np.int64),
    )


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_logits(
    query: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor | None,
    catalog_t: torch.Tensor | None,
    *,
    space: str,
    curvature: float,
    temperature: float,
    mask_self: bool,
) -> torch.Tensor:
    if space == "euclidean":
        raw = query @ candidate_weight.t()
    elif space == "hyperbolic":
        raw = -curvature_distance(
            query, candidate_weight, curvature=curvature
        )
    else:
        raise ValueError(space)
    logits = raw * float(temperature)
    if mask_self and anchor_item_ids is not None:
        self_mask = catalog_t.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
        logits = logits.masked_fill(self_mask, NO_SELF_LOGIT)
    return logits


def initial_logit_std(
    *,
    dim: int,
    space: str,
    fuse_normalize: bool,
    curvature: float,
    max_norm: float,
    views_t,
    valid_t,
    anchor_t,
    catalog_t,
    device: torch.device,
    seed: int = M.SEED,
) -> float:
    """Training-batch-only initialization std over non-self candidate logits."""
    set_seed(seed)
    fusion = ControlledViewFusion(
        num_views=len(M.MOTIF_NAMES),
        view_dim=M.VIEW_DIM,
        fusion_dim=int(dim),
        fuse_normalize=fuse_normalize,
        max_norm=max_norm,
    ).to(device)
    candidates = nn.Embedding(len(catalog_t), int(dim)).to(device)
    nn.init.xavier_normal_(candidates.weight)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused, item_valid = fusion(views_t, valid_t)
        keep = item_valid.detach().cpu().numpy()
        batch_anchor = anchor_t[:CALIBRATION_ANCHORS]
        raw = build_logits(
            fused[batch_anchor], candidates.weight,
            batch_anchor if space == "hyperbolic" or fuse_normalize else batch_anchor,
            catalog_t,
            space=space,
            curvature=curvature,
            temperature=1.0,
            mask_self=False,
        )
        self_mask = catalog_t.unsqueeze(0) == batch_anchor.unsqueeze(1)
        valid_scores = raw[~self_mask]
        std = float(valid_scores.std(unbiased=False).item())
    return std


def train_group(
    *,
    group: str,
    device: torch.device,
    dim: int,
    curvature: float,
    max_norm: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    log_every: int,
    tag: str,
):
    spec = GROUP_SPECS[group]
    space = spec["space"]
    fuse_normalize = spec["fuse_normalize"]
    views, valids = load_views()
    anchor_ids, target_ids, val_anchor_ids, val_target_ids, catalog_ids = (
        train_and_valid_events()
    )
    torch.use_deterministic_algorithms(True, warn_only=True)
    set_seed(seed)
    views_t = [torch.as_tensor(views[name], dtype=torch.float32, device=device)
               for name in M.MOTIF_NAMES]
    valid_t = [torch.as_tensor(valids[name], dtype=torch.bool, device=device)
               for name in M.MOTIF_NAMES]
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device)
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    with torch.no_grad():
        probe = ControlledViewFusion(
            num_views=len(M.MOTIF_NAMES), view_dim=M.VIEW_DIM,
            fusion_dim=int(dim), fuse_normalize=fuse_normalize,
            max_norm=max_norm,
        ).to(device)
        _, probe_valid = probe(views_t, valid_t)
        valid_probe = probe_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_probe[int(a)]) and int(t) in catalog_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device)

    # Deterministic training-split-only temperature calibration.
    if group == "A":
        temperature = 1.0
        reference_std = None
        unscaled_std = None
    else:
        reference_std = initial_logit_std(
            dim=dim, space="euclidean", fuse_normalize=True,
            curvature=curvature, max_norm=max_norm,
            views_t=views_t, valid_t=valid_t,
            anchor_t=anchor_t, catalog_t=catalog_t, device=device, seed=seed,
        )
        unscaled_std = initial_logit_std(
            dim=dim, space=space, fuse_normalize=fuse_normalize,
            curvature=curvature, max_norm=max_norm,
            views_t=views_t, valid_t=valid_t,
            anchor_t=anchor_t, catalog_t=catalog_t, device=device, seed=seed,
        )
        if unscaled_std <= 0.0 or not np.isfinite(unscaled_std):
            raise RuntimeError("non-finite initial logit std")
        temperature = float(reference_std / unscaled_std)

    # Actual training model built from a fresh seed-42 RNG state.
    set_seed(seed)
    fusion = ControlledViewFusion(
        num_views=len(M.MOTIF_NAMES), view_dim=M.VIEW_DIM,
        fusion_dim=int(dim), fuse_normalize=fuse_normalize,
        max_norm=max_norm,
    ).to(device)
    candidates = nn.Embedding(len(catalog_ids), int(dim)).to(device)
    nn.init.xavier_normal_(candidates.weight)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(fusion.parameters()), "weight_decay": float(weight_decay)},
            {"params": list(candidates.parameters()),
             "weight_decay": float(M.CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    parameters = list(fusion.parameters()) + list(candidates.parameters())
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
            logits = build_logits(
                fused_all[batch_anchor], candidates.weight,
                batch_anchor, catalog_t,
                space=space, curvature=curvature, temperature=temperature,
                mask_self=(space == "hyperbolic"),
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss epoch={epoch} group={group}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % log_every == 0 or epoch == int(epochs)):
            print(f"[rq3rev:{tag}] epoch={epoch} loss={mean_loss:.6f}", flush=True)

    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        coords = fused_all.detach().cpu().numpy().astype(np.float32)
        valid = item_valid.detach().cpu().numpy().astype(bool)
        coords[~valid] = 0.0

        def ranking_metrics(anchors_np, targets_np):
            target_rows = np.asarray(
                [catalog_index[int(t)] for t in targets_np if int(t) in catalog_index],
                dtype=np.int64,
            )
            keep_v = np.asarray([
                bool(valid[int(a)]) and int(t) in catalog_index
                for a, t in zip(anchors_np, targets_np)
            ])
            a_ids = np.asarray(anchors_np, dtype=np.int64)[keep_v]
            t_ids = np.asarray(targets_np, dtype=np.int64)[keep_v]
            t_rows = np.asarray(
                [catalog_index[int(t)] for t in t_ids], dtype=np.int64
            )
            if a_ids.size == 0:
                return {"events": 0, "loss": None, "top1": None, "top5": None, "top10": None}
            a_t = torch.as_tensor(a_ids, dtype=torch.long, device=device)
            t_t = torch.as_tensor(t_rows, dtype=torch.long, device=device)
            hits = {1: 0, 5: 0, 10: 0}
            loss_sum = 0.0
            for start in range(0, a_ids.size, 2048):
                chunk = slice(start, min(start + 2048, a_ids.size))
                logits = build_logits(
                    fused_all[a_t[chunk]], candidates.weight,
                    a_t[chunk], catalog_t,
                    space=space, curvature=curvature, temperature=temperature,
                    mask_self=(space == "hyperbolic"),
                )
                loss_sum += float(
                    F.cross_entropy(logits, t_t[chunk], reduction="sum").item()
                )
                for k in hits:
                    top = torch.topk(logits, k=k, dim=1).indices
                    hits[k] += int((top == t_t[chunk].unsqueeze(1)).any(dim=1).sum().item())
            return {
                "events": int(a_ids.size),
                "loss": loss_sum / float(a_ids.size),
                "top1": hits[1] / float(a_ids.size),
                "top5": hits[5] / float(a_ids.size),
                "top10": hits[10] / float(a_ids.size),
            }

        train_metrics = ranking_metrics(anchor_ids, target_ids)
        valid_metrics = ranking_metrics(val_anchor_ids, val_target_ids)

    valid_coords = coords[valid]
    norms = np.linalg.norm(valid_coords, axis=1)
    covariance = np.cov(valid_coords, rowvar=False, bias=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
    effective_rank = float(
        (eigenvalues.sum() ** 2) / max((eigenvalues ** 2).sum(), 1e-30)
    )
    eigenvalues_norm = eigenvalues / max(eigenvalues.sum(), 1e-30)
    coordinates = {
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "norm_quantiles_10_50_90": [float(x) for x in np.quantile(norms, [0.1, 0.5, 0.9])],
        "mean_pairwise_cos": float(
            np.linalg.norm(valid_coords.mean(axis=0)) ** 2
            / max(np.mean(np.linalg.norm(valid_coords, axis=1) ** 2), 1e-30)
        ),
        "effective_rank": effective_rank,
        "top1_variance_fraction": float(eigenvalues_norm[0]),
        "dimension_variance": [float(x) for x in eigenvalues_norm.tolist()],
    }
    if space == "hyperbolic":
        tangent_t = torch.from_numpy(coords).to(torch.float64)
        point = expmap0(tangent_t)
        recovered = logmap0(point).to(torch.float32).numpy()
        constraint = -(point[:, 0] ** 2) + (point[:, 1:] ** 2).sum(dim=-1)
        coordinates["roundtrip_logmap_expmap_max_abs"] = float(
            np.max(np.abs(recovered[valid] - coords[valid]))
        )
        coordinates["hyperboloid_constraint_max_abs"] = float(
            (constraint + 1.0).abs().max().item()
        )
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    target_path = TARGET_DIR / f"rq3rev_{tag}_target.npz"
    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": int(seed),
        "coord_dim": int(dim),
        "second_order": float(M.SECOND_ORDER),
        "fusion_epochs": int(epochs),
        "fusion_batch_size": int(batch_size),
        "event_count": int(event_count),
        "catalog_size": int(len(catalog_ids)),
    }
    n = coords.shape[0]
    digest = M.compute_target_digest(
        coords, valid.astype(np.uint8), np.arange(n, dtype=np.int64), header
    )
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
        seed=np.array(int(seed), dtype=np.int64),
        coord_dim=np.array(int(dim), dtype=np.int64),
        second_order=np.array(M.SECOND_ORDER, dtype=np.float64),
        fusion_epochs=np.array(int(epochs), dtype=np.int64),
        fusion_batch_size=np.array(int(batch_size), dtype=np.int64),
        event_count=np.array(int(event_count), dtype=np.int64),
        catalog_size=np.array(int(len(catalog_ids)), dtype=np.int64),
        curvature=np.array(float(curvature), dtype=np.float64),
        fuse_normalize=np.array(bool(fuse_normalize)),
        max_norm=np.array(float(max_norm), dtype=np.float64),
        temperature=np.array(float(temperature), dtype=np.float64),
        space=np.array(space),
    )
    stats = {
        "schema": "genrec.rq3rev.group_target/1",
        "tag": tag,
        "group": group,
        "label": spec["label"],
        "space": space,
        "fuse_normalize": bool(fuse_normalize),
        "max_norm": float(max_norm),
        "curvature": float(curvature),
        "dim": int(dim),
        "temperature": float(temperature),
        "temperature_target_std": reference_std,
        "unscaled_initial_logit_std": unscaled_std,
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": sha256(target_path),
        "content_digest": digest,
        "header": header,
        "fusion": {
            "events": int(event_count),
            "dropped_events": int(len(keep) - event_count),
            "catalog": int(len(catalog_ids)),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "view_normalize": bool(M.VIEW_NORMALIZE),
            "candidate_weight_decay": float(M.CANDIDATE_WEIGHT_DECAY),
            "self_exclusion_hyperbolic": bool(space == "hyperbolic"),
            "initial_loss": float(first_loss),
            "final_loss": float(last_loss),
            "training_loss": train_metrics["loss"],
            "training_top1": train_metrics["top1"],
            "training_top5": train_metrics["top5"],
            "training_top10": train_metrics["top10"],
            "validation_events": valid_metrics["events"],
            "validation_loss": valid_metrics["loss"],
            "validation_top1": valid_metrics["top1"],
            "validation_top5": valid_metrics["top5"],
            "validation_top10": valid_metrics["top10"],
        },
        "coordinates": coordinates,
        "coverage": float(valid.mean()),
        "device": str(device),
    }
    stats_path = TARGET_DIR / f"rq3rev_{tag}_stats.json"
    stats_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "tag": tag,
        "group": group,
        "temperature": temperature,
        "unscaled_std": unscaled_std,
        "target_sha256": stats["target_sha256"],
        "digest": digest,
        "train_top10": train_metrics["top10"],
        "valid_top10": valid_metrics["top10"],
        "eff_rank": effective_rank,
        "norm_mean": coordinates["norm_mean"],
    }, indent=2, ensure_ascii=False), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=sorted(GROUP_SPECS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--max-norm", type=float, default=DEFAULT_MAX_NORM)
    parser.add_argument("--epochs", type=int, default=M.FUSION_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=M.FUSION_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=M.FUSION_LR)
    parser.add_argument("--weight-decay", type=float, default=M.FUSION_WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=M.SEED)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tag = args.tag or f"{args.group}"
    train_group(
        group=args.group,
        device=device,
        dim=int(args.dim),
        curvature=float(args.curvature),
        max_norm=float(args.max_norm),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        seed=int(args.seed),
        log_every=int(args.log_every),
        tag=tag,
    )


if __name__ == "__main__":
    main()
