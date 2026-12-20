#!/usr/bin/env python3
"""Train one decoupled bounded-radius control: Euclidean or hyperbolic."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from tools.research.rq3_revision2_radial import (
    R_MAX,
    R_MIN,
    RadialGeometryModel,
)
from tools.research.rq3_revision_run_group import (
    load_views,
    set_seed,
    train_and_valid_events,
)
from tools.research.rq3_revision_geometry import M, REPO

OUT_DIR = REPO / "results/research/rq3_revision2"
TARGET_DIR = OUT_DIR / "targets"
TRAIN_PATH = REPO / "results/stage0_build_parquet_2018/train.parquet"
CALIBRATION_ANCHORS = 512


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_logit_std(
    *,
    geometry: str,
    device: torch.device,
    dim: int,
    curvature: float,
    r_min: float,
    r_max: float,
    radial_mode: str,
    radial_scale: float,
    views_t,
    valid_t,
    anchor_t,
    catalog_t,
    seed: int,
) -> float:
    set_seed(seed)
    model = RadialGeometryModel(
        num_items=len(catalog_t),
        num_views=len(M.MOTIF_NAMES),
        view_dim=M.VIEW_DIM,
        fusion_dim=int(dim),
        geometry=geometry,
        curvature=curvature,
        r_min=r_min,
        r_max=r_max,
        radial_mode=radial_mode,
        radial_scale=radial_scale,
    ).to(device)
    model.eval()
    with torch.no_grad():
        coords, _ = model.item_coords(views_t, valid_t)
        candidates = model.candidate_coords()
        batch_anchor = anchor_t[:CALIBRATION_ANCHORS]
        raw = model.logits(
            coords, candidates, batch_anchor, catalog_t,
            temperature=1.0, mask_self=False,
        )
        self_mask = catalog_t.unsqueeze(0) == batch_anchor.unsqueeze(1)
        scores = raw[~self_mask]
        std = float(scores.std(unbiased=False).item())
    return std


def item_support_popularity():
    import pandas as pd
    frame = pd.read_parquet(TRAIN_PATH)
    last = frame.groupby("user", sort=False).tail(1)
    support = Counter()
    popularity = Counter()
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(x) for x in history] + [int(target)]
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left == right:
                continue
            support[left] += 1
            popularity[right] += 1
    n = 9922
    return (
        np.asarray([support[i] for i in range(n)], dtype=np.float64),
        np.asarray([popularity[i] for i in range(n)], dtype=np.float64),
    )


def run_group(
    *,
    geometry: str,
    device: torch.device,
    dim: int,
    curvature: float,
    r_min: float,
    r_max: float,
    radial_mode: str,
    radial_scale: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    log_every: int,
    tag: str,
):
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
    any_valid = np.logical_or.reduce([valids[name] for name in M.MOTIF_NAMES])
    keep = np.asarray([
        bool(any_valid[int(a)]) and int(t) in catalog_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    target_index = np.asarray(
        [catalog_index[int(t)] for t in target_ids], dtype=np.int64
    )
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device)

    # For the Euclidean/reference group, temperature=1 is the reference scale;
    # for every group we calibrate against the Euclidean decoupled model's
    # initial non-self logit std at the same dimension/configuration.
    reference_std = raw_logit_std(
        geometry="euclidean", device=device, dim=dim, curvature=curvature,
        r_min=r_min, r_max=r_max, radial_mode=radial_mode,
        radial_scale=radial_scale, views_t=views_t, valid_t=valid_t,
        anchor_t=anchor_t, catalog_t=catalog_t, seed=seed,
    )
    if geometry == "euclidean":
        unscaled_std = reference_std
        temperature = 1.0
    else:
        unscaled_std = raw_logit_std(
            geometry="hyperbolic", device=device, dim=dim, curvature=curvature,
            r_min=r_min, r_max=r_max, radial_mode=radial_mode,
            radial_scale=radial_scale, views_t=views_t, valid_t=valid_t,
            anchor_t=anchor_t, catalog_t=catalog_t, seed=seed,
        )
        if unscaled_std <= 0 or not np.isfinite(unscaled_std):
            raise RuntimeError("non-finite hyperbolic initial logit std")
        temperature = float(reference_std / unscaled_std)

    set_seed(seed)
    model = RadialGeometryModel(
        num_items=len(catalog_ids),
        num_views=len(M.MOTIF_NAMES),
        view_dim=M.VIEW_DIM,
        fusion_dim=int(dim),
        geometry=geometry,
        curvature=curvature,
        r_min=r_min,
        r_max=r_max,
        radial_mode=radial_mode,
        radial_scale=radial_scale,
    ).to(device)
    fusion_params = list(model.fusion.parameters()) + list(model.anchor_radial.parameters())
    candidate_params = (
        list(model.candidate_direction.parameters())
        + list(model.candidate_radial.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_params, "weight_decay": float(weight_decay)},
            {"params": candidate_params,
             "weight_decay": float(M.CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    parameters = fusion_params + candidate_params
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        model.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            coords, _ = model.item_coords(views_t, valid_t)
            candidates = model.candidate_coords()
            logits = model.logits(
                coords, candidates, batch_anchor, catalog_t,
                temperature=temperature, mask_self=True,
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss epoch={epoch} tag={tag}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % log_every == 0 or epoch == int(epochs)):
            print(f"[rq3rev2:{tag}] epoch={epoch} loss={mean_loss:.6f}", flush=True)

    model.eval()
    with torch.no_grad():
        coords, item_valid = model.item_coords(views_t, valid_t)
        candidates = model.candidate_coords()
        coords_np = coords.detach().cpu().numpy().astype(np.float32)
        valid = item_valid.detach().cpu().numpy().astype(bool)
        coords_np[~valid] = 0.0

        def metrics(anchors_np, targets_np):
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
                return {"events": 0}
            a_t = torch.as_tensor(a_ids, dtype=torch.long, device=device)
            t_t = torch.as_tensor(t_rows, dtype=torch.long, device=device)
            hits = {1: 0, 5: 0, 10: 0}
            loss_sum = 0.0
            for start in range(0, a_ids.size, 2048):
                chunk = slice(start, min(start + 2048, a_ids.size))
                logits = model.logits(
                    coords, candidates, a_t[chunk], catalog_t,
                    temperature=temperature, mask_self=True,
                )
                loss_sum += float(
                    F.cross_entropy(logits, t_t[chunk], reduction="sum").item()
                )
                for k in hits:
                    top = torch.topk(logits, k=k, dim=1).indices
                    hits[k] += int(
                        (top == t_t[chunk].unsqueeze(1)).any(dim=1).sum().item()
                    )
            return {
                "events": int(a_ids.size),
                "loss": loss_sum / float(a_ids.size),
                "top1": hits[1] / float(a_ids.size),
                "top5": hits[5] / float(a_ids.size),
                "top10": hits[10] / float(a_ids.size),
            }

        train_metrics = metrics(anchor_ids, target_ids)
        valid_metrics = metrics(val_anchor_ids, val_target_ids)
        # Learned radii are bounded explicitly: coords norm = radius.
        norms = np.linalg.norm(coords_np[valid], axis=1)
        covariance = np.cov(coords_np[valid], rowvar=False, bias=True)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
        eff_rank = float(
            (eigenvalues.sum() ** 2) / max((eigenvalues ** 2).sum(), 1e-30)
        )
        support, popularity = item_support_popularity()
        valid_ids = np.flatnonzero(valid)
        radius_support_spearman = float(
            spearmanr(norms, support[valid_ids]).statistic
        )
        radius_popularity_spearman = float(
            spearmanr(norms, popularity[valid_ids]).statistic
        )

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    target_path = TARGET_DIR / f"{tag}_target.npz"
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
    n = coords_np.shape[0]
    digest = M.compute_target_digest(
        coords_np, valid.astype(np.uint8), np.arange(n, dtype=np.int64), header
    )
    np.savez(
        target_path,
        coords=coords_np.astype(np.float32),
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
        r_min=np.array(float(r_min), dtype=np.float64),
        r_max=np.array(float(r_max), dtype=np.float64),
        temperature=np.array(float(temperature), dtype=np.float64),
        geometry=np.array(geometry),
    )
    stats = {
        "schema": "genrec.rq3rev2.decoupled_radial/1",
        "tag": tag,
        "geometry": geometry,
        "dim": int(dim),
        "curvature": float(curvature),
        "r_min": float(r_min),
        "r_max": float(r_max),
        "radial_mode": radial_mode,
        "radial_scale": float(radial_scale),
        "temperature": float(temperature),
        "temperature_reference_std": reference_std,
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
            "candidate_weight_decay": float(M.CANDIDATE_WEIGHT_DECAY),
            "initial_loss": float(first_loss),
            "final_loss": float(last_loss),
            "training_loss": train_metrics.get("loss"),
            "training_top1": train_metrics.get("top1"),
            "training_top5": train_metrics.get("top5"),
            "training_top10": train_metrics.get("top10"),
            "validation_events": valid_metrics.get("events"),
            "validation_loss": valid_metrics.get("loss"),
            "validation_top1": valid_metrics.get("top1"),
            "validation_top5": valid_metrics.get("top5"),
            "validation_top10": valid_metrics.get("top10"),
        },
        "coordinates": {
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "norm_quantiles_0_10_50_90_100": [
                float(x) for x in np.quantile(norms, [0.0, 0.1, 0.5, 0.9, 1.0])
            ],
            "fraction_within_5pct_of_bounds": float(
                np.mean(
                    (norms <= r_min + 0.05 * (r_max - r_min))
                    | (norms >= r_max - 0.05 * (r_max - r_min))
                )
            ),
            "mean_pairwise_cos": float(
                np.linalg.norm(coords_np[valid].mean(axis=0)) ** 2
                / max(np.mean(norms ** 2), 1e-30)
            ),
            "effective_rank": eff_rank,
            "top1_variance_fraction": float(
                eigenvalues[0] / max(eigenvalues.sum(), 1e-30)
            ),
            "dimension_variance": [
                float(x) for x in (eigenvalues / max(eigenvalues.sum(), 1e-30)).tolist()
            ],
            "radius_vs_train_support_spearman": radius_support_spearman,
            "radius_vs_train_popularity_spearman": radius_popularity_spearman,
        },
        "coverage": float(valid.mean()),
        "device": str(device),
    }
    stats_path = TARGET_DIR / f"{tag}_stats.json"
    stats_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "tag": tag,
        "geometry": geometry,
        "temperature": temperature,
        "reference_std": reference_std,
        "unscaled_std": unscaled_std,
        "val_top10": valid_metrics.get("top10"),
        "val_top5": valid_metrics.get("top5"),
        "train_top10": train_metrics.get("top10"),
        "eff_rank": eff_rank,
        "radius_mean_std": [float(norms.mean()), float(norms.std())],
        "radius_support_spearman": radius_support_spearman,
        "fraction_bounds": stats["coordinates"]["fraction_within_5pct_of_bounds"],
        "target_sha256": stats["target_sha256"],
    }, indent=2, ensure_ascii=False), flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True, choices=["euclidean", "hyperbolic"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--curvature", type=float, default=1.0)
    parser.add_argument("--r-min", type=float, default=R_MIN)
    parser.add_argument("--r-max", type=float, default=R_MAX)
    parser.add_argument("--radial-mode", default="bounded",
                        choices=["bounded", "rms_normalized"])
    parser.add_argument("--radial-scale", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=M.FUSION_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=M.FUSION_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=M.FUSION_LR)
    parser.add_argument("--weight-decay", type=float, default=M.FUSION_WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=M.SEED)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    run_group(
        geometry=args.geometry,
        device=device,
        dim=int(args.dim),
        curvature=float(args.curvature),
        r_min=float(args.r_min),
        r_max=float(args.r_max),
        radial_mode=args.radial_mode,
        radial_scale=float(args.radial_scale),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        seed=int(args.seed),
        log_every=int(args.log_every),
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
