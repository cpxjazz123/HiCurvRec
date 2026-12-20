#!/usr/bin/env python3.10
"""Experiment 5: does hyperbolic ranking supervision learn representations that
better preserve the true prediction relation?

Controlled comparison: identical motif views, identical ViewFusion architecture,
identical next-item ranking samples/batches/initialization, identical optimizer
and budget; only the next-item ranking geometry differs:
  * Euclidean: score(i,j) = fused_i · prototype_j with unit-norm prototype rows.
  * Hyperbolic: score(i,j) = -d_Lorentz(exp_0(fused_i), exp_0(prototype_j))
    with unit-norm prototype rows and curvature c=1.
After training, native pairwise item distances are compared with the empirical
prediction relation D_pred from Experiment 1 and with held-out valid/test
next-item pair separation.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from tools.research.prediction_geometry import core as C
from tools.research.prediction_geometry import experiment2 as E


OUTPUT_DIR = C.REPO_ROOT / "results" / "research" / "prediction_geometry"
OUTPUT_JSON = OUTPUT_DIR / "experiment5_results.json"
REFERENCE_TREE = (
    C.REPO_ROOT
    / "stage2_RQ-VAE"
    / "TIGER_2018_motifgraphsid_v120_hyperbolic_rq"
)
MODULE_PATH = REFERENCE_TREE / "motifgraphsid.py"

MOTIF_EPOCHS = 500
DYNAMIC_EPOCHS = 500
BATCH_SIZE = 2048
LR = 1e-3
WEIGHT_DECAY = 1e-4
CANDIDATE_WEIGHT_DECAY = 0.1
TRAIN_SEEDS = (2026, 2027)
GEOMETRIES = ("Euclidean", "Hyperbolic")
SUPPORT_MIN = 50
TORCH_THREADS = 4
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
_SINH1_SQ_HALF = 0.5 * math.sinh(1.0) ** 2


def _unit_hyperbolic_logits(
    left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """Lorentz negative distance for unit-norm tangent vectors (curvature -1)."""
    dot = torch.clamp(left @ right.T, -1.0, 1.0)
    angular = _SINH1_SQ_HALF * torch.clamp(1.0 - dot, min=0.0)
    distance = 2.0 * torch.asinh(torch.sqrt(angular + 1e-12))
    return -distance


def _load_motif_module():
    spec = importlib.util.spec_from_file_location("motifgraphsid_ref", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load motifgraphsid reference module")
    module = importlib.util.module_from_spec(spec)
    sys.modules["motifgraphsid_ref"] = module
    spec.loader.exec_module(module)
    return module


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _build_motif_views(M, events: list[C.TrainingEvent]):
    started = time.time()
    prefix_graph = C.build_prefix_graph(events, C.N_ITEMS)
    weights = M.motif_edge_weights(prefix_graph)
    views: list[np.ndarray] = []
    valid: list[np.ndarray] = []
    view_stats = {}
    for index, name in enumerate(M.MOTIF_NAMES):
        operator = M.motif_diffusion(weights[name], second_order=M.SECOND_ORDER)
        coords, view_valid = M.truncated_view_coordinates(
            operator, rank=M.VIEW_DIM, seed=M.SEED + index
        )
        views.append(coords.astype(np.float32))
        valid.append(view_valid.astype(bool))
        view_stats[name] = {
            "operator_nnz": int(operator.nnz),
            "nonempty_rows": int(view_valid.sum()),
        }
    return views, valid, view_stats, float(time.time() - started)


def _training_events(events: list[C.TrainingEvent]):
    anchors = np.asarray([int(event.history[-1]) for event in events], dtype=np.int64)
    targets = np.asarray([int(event.target) for event in events], dtype=np.int64)
    frame = pd.read_parquet(C.TRAIN_PATH)
    catalog_set = set(int(x) for x in frame["target"].unique())
    for event in events:
        catalog_set.update(int(x) for x in event.history)
        catalog_set.add(int(event.target))
    catalog_ids = np.asarray(sorted(catalog_set), dtype=np.int64)
    index = {int(item): i for i, item in enumerate(catalog_ids)}
    target_full = np.asarray([index[int(t)] for t in targets], dtype=np.int64)
    return anchors, targets, catalog_ids, target_full


def _train_fusion_geometry(
    M,
    *,
    geometry: str,
    views: list[np.ndarray],
    valid: list[np.ndarray],
    anchors: np.ndarray,
    targets: np.ndarray,
    catalog_ids: np.ndarray,
    target_full: np.ndarray,
    seed: int,
    epochs: int = DYNAMIC_EPOCHS,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.set_num_threads(TORCH_THREADS)
    device = torch.device(DEVICE)
    views_t = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]
    valid_t = [torch.as_tensor(v, dtype=torch.bool, device=device) for v in valid]
    fusion = M.ViewFusion().to(device)
    n_catalog = len(catalog_ids)
    prototype_table = torch.nn.Parameter(
        torch.empty((n_catalog, M.FUSION_DIM), dtype=torch.float32, device=device)
    )
    torch.nn.init.xavier_normal_(prototype_table)
    full_index = {int(item): index for index, item in enumerate(catalog_ids)}
    keep = np.asarray([int(a) in full_index for a in anchors.tolist()], dtype=bool)
    keep_anchor = anchors[keep]
    keep_target = target_full[keep]
    anchor_t = torch.as_tensor(keep_anchor, dtype=torch.long, device=device)
    target_t = torch.as_tensor(keep_target, dtype=torch.long, device=device)
    parameters = list(fusion.parameters()) + [prototype_table]
    optimizer = torch.optim.AdamW(
        [
            {"params": list(fusion.parameters()), "weight_decay": WEIGHT_DECAY},
            {
                "params": [prototype_table],
                "weight_decay": CANDIDATE_WEIGHT_DECAY,
            },
        ],
        lr=LR,
    )
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    event_count = len(anchor_t)
    history: list[dict[str, float]] = []
    started = time.time()
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE].to(device)
            batch_anchor = anchor_t[indices]
            batch_target = target_t[indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, has_any = fusion(views_t, valid_t)
            query = fused_all[batch_anchor]
            prototypes = F.normalize(prototype_table, dim=1, eps=1e-12)
            if geometry == "Euclidean":
                logits = query @ prototypes.T
            elif geometry == "Hyperbolic":
                logits = _unit_hyperbolic_logits(query, prototypes)
            else:
                raise ValueError(f"unknown geometry {geometry!r}")
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    f"non-finite ranking loss geometry={geometry} epoch={epoch}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            history.append(
                {
                    "epoch": int(epoch),
                    "loss": float(np.mean(losses)),
                    "elapsed_s": float(time.time() - started),
                }
            )
            print(
                f"[exp5] {geometry} seed={seed} epoch={epoch}/{epochs} "
                f"loss={history[-1]['loss']:.6f} "
                f"elapsed={history[-1]['elapsed_s']:.1f}s",
                flush=True,
            )
    fusion.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        prototypes = F.normalize(prototype_table, dim=1, eps=1e-12)
        logits_list = []
        for start in range(0, event_count, 4096):
            chunk = slice(start, min(start + 4096, event_count))
            query = fused_all[anchor_t[chunk]]
            if geometry == "Euclidean":
                logits = query @ prototypes.T
            else:
                logits = _unit_hyperbolic_logits(query, prototypes)
            logits_list.append(logits.detach().cpu())
        train_logits = torch.cat(logits_list, dim=0)
        train_top = {}
        for k in (1, 5, 10):
            top = torch.topk(
                train_logits, k=min(k, train_logits.shape[1]), dim=1
            ).indices
            train_top[f"top{k}"] = float(
                (top == target_t.detach().cpu().unsqueeze(1))
                .any(dim=1)
                .float()
                .mean()
                .item()
            )
        fused_np = fused_all.detach().cpu().numpy().astype(np.float32)
        valid_np = item_valid.detach().cpu().numpy().astype(bool)
    return {
        "geometry": geometry,
        "seed": int(seed),
        "epochs": int(epochs),
        "events": int(event_count),
        "final_loss": float(history[-1]["loss"]),
        "initial_loss": float(history[0]["loss"]),
        "training_top": train_top,
        "history": history,
        "fused": fused_np,
        "item_valid": valid_np,
        "product_catalog_size": int(n_catalog),
        "runtime_seconds": float(time.time() - started),
    }


def _model_distance_matrix(
    fused: np.ndarray,
    support_items: np.ndarray,
    geometry: str,
) -> np.ndarray:
    coords = torch.as_tensor(
        fused[support_items], dtype=torch.float32, device=DEVICE
    )
    with torch.no_grad():
        matrix = E.pairwise_distance_matrix(coords, geometry)
        return matrix.detach().cpu().numpy().astype(np.float64)


def _relation_metrics(
    D_model: np.ndarray,
    D_pred: np.ndarray,
) -> dict[str, Any]:
    n = D_pred.shape[0]
    iu, ju = np.triu_indices(n, 1)
    model_vals = D_model[iu, ju]
    target_vals = D_pred[iu, ju].astype(np.float64)
    pearson = float(pearsonr(model_vals, target_vals).statistic)
    spearman = float(spearmanr(model_vals, target_vals).statistic)
    # Linear calibration target ~ a * model + b for scale-aware RMSE/R2.
    design = np.stack([model_vals, np.ones_like(model_vals)], axis=1)
    coeff, *_ = np.linalg.lstsq(design, target_vals, rcond=None)
    fit = design @ coeff
    residual = target_vals - fit
    total = target_vals - target_vals.mean()
    r2 = float(1.0 - np.sum(residual ** 2) / max(np.sum(total ** 2), 1e-30))
    rel_rmse = float(
        math.sqrt(np.mean(residual ** 2))
        / max(float(np.sqrt(np.mean(target_vals ** 2))), 1e-30)
    )
    lower = float(np.quantile(target_vals, 1.0 / 3.0))
    upper = float(np.quantile(target_vals, 2.0 / 3.0))
    masks = {
        "fine": target_vals <= lower,
        "medium": (target_vals > lower) & (target_vals <= upper),
        "coarse": target_vals > upper,
    }
    band_spearman = {
        name: float(spearmanr(model_vals[mask], target_vals[mask]).statistic)
        if int(mask.sum()) > 2 and float(np.std(model_vals[mask])) > 0
        and float(np.std(target_vals[mask])) > 0 else float("nan")
        for name, mask in masks.items()
    }
    return {
        "pearson": pearson,
        "spearman": spearman,
        "linear_calibration_slope": float(coeff[0]),
        "linear_calibration_intercept": float(coeff[1]),
        "linear_r2": r2,
        "linear_calibrated_relative_rmse": rel_rmse,
        "band_spearman": band_spearman,
    }


def _paired_heldout_difference(
    D_E: np.ndarray,
    D_H: np.ndarray,
    items: np.ndarray,
    anchors: np.ndarray,
    targets: np.ndarray,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    n = len(items)
    index = {int(item): row for row, item in enumerate(items)}
    unique_pairs: set[tuple[int, int]] = set()
    for anchor, target in zip(anchors.tolist(), targets.tolist()):
        i = index.get(int(anchor))
        j = index.get(int(target))
        if i is not None and j is not None and i != j:
            unique_pairs.add((i, j))
    if not unique_pairs:
        return {"n_unique_pairs": 0}
    pairs = np.asarray(sorted(unique_pairs), dtype=np.int64)
    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]

    def local_diff(D: np.ndarray) -> np.ndarray:
        pair_d = D[i_idx, j_idx]
        row_sums = D.sum(axis=1)
        other_mean = (row_sums[i_idx] - pair_d) / max(n - 2, 1)
        return other_mean - pair_d

    def row_rank_and_gap(D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pair_d = D[i_idx, j_idx]
        row = D[i_idx]
        # Row-wise rank percentile of the held-out target among all other items.
        row_rank = np.empty(len(pairs), dtype=np.float64)
        for pos, (anchor_row, target_col) in enumerate(zip(i_idx, j_idx)):
            others = np.delete(row[pos], [anchor_row, target_col])
            row_rank[pos] = float(np.mean(others < pair_d[pos]))
        row_sums = D.sum(axis=1)
        other_mean = (row_sums[i_idx] - pair_d) / max(n - 2, 1)
        relative_gap = (other_mean - pair_d) / np.maximum(other_mean, 1e-12)
        return row_rank, relative_gap, other_mean - pair_d

    diff_e = local_diff(D_E)
    diff_h = local_diff(D_H)
    rank_e, gap_e, _ = row_rank_and_gap(D_E)
    rank_h, gap_h, _ = row_rank_and_gap(D_H)
    rng = np.random.default_rng(int(seed))

    def bootstrap_summary(values: np.ndarray) -> list[float]:
        boot = np.empty(bootstrap_samples, dtype=np.float64)
        for b in range(bootstrap_samples):
            sample = rng.integers(0, len(values), size=len(values))
            boot[b] = float(values[sample].mean())
        return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]

    paired_local = diff_h - diff_e
    paired_gap = gap_h - gap_e
    paired_rank = rank_e - rank_h  # positive means Hyperbolic is closer in row rank
    return {
        "n_unique_pairs": int(len(pairs)),
        "mean_local_diff_E": float(diff_e.mean()),
        "mean_local_diff_H": float(diff_h.mean()),
        "mean_paired_H_minus_E": float(paired_local.mean()),
        "bootstrap_ci95_H_minus_E": bootstrap_summary(paired_local),
        "mean_relative_local_gap_E": float(gap_e.mean()),
        "mean_relative_local_gap_H": float(gap_h.mean()),
        "mean_paired_gap_H_minus_E": float(paired_gap.mean()),
        "bootstrap_ci95_gap_H_minus_E": bootstrap_summary(paired_gap),
        "mean_row_rank_percentile_E": float(rank_e.mean()),
        "mean_row_rank_percentile_H": float(rank_h.mean()),
        "mean_paired_rank_E_minus_H": float(paired_rank.mean()),
        "bootstrap_ci95_rank_E_minus_H": bootstrap_summary(paired_rank),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[exp5] loading reference module {MODULE_PATH}", flush=True)
    M = _load_motif_module()
    if DEVICE.startswith("cuda"):
        with torch.no_grad():
            _qa = torch.nn.functional.normalize(
                torch.randn(17, 32, device=DEVICE), dim=1
            )
            _qb = torch.nn.functional.normalize(
                torch.randn(11, 32, device=DEVICE), dim=1
            )
            _diff = (
                _unit_hyperbolic_logits(_qa, _qb)
                - (-M.hyperbolic_distance_tangent_matrix(_qa, _qb))
            ).abs().max().item()
            print(f"[exp5] unit hyperbolic logits max diff vs reference={_diff:.2e}", flush=True)
    events = C.load_training_events()
    src, dst, _users = C.extract_transitions(events)
    pair_counts, out_degree, _in_degree = C.count_transitions(src, dst)
    support_items = C.support_items(out_degree, SUPPORT_MIN)
    D_pred = C.jsd_distance_matrix(support_items, pair_counts)
    views, valid, view_stats, view_build_s = _build_motif_views(M, events)
    print(
        f"[exp5] views built in {view_build_s:.1f}s; "
        f"context_valid={int(np.logical_or.reduce(valid).sum())}/9922",
        flush=True,
    )
    anchors, targets, catalog_ids, target_full = _training_events(events)
    valid_catalog = np.logical_or.reduce(valid)
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    keep = np.asarray(
        [
            bool(valid_catalog[int(a)])
            and bool(valid_catalog[int(t)])
            and int(t) in catalog_index
            for a, t in zip(anchors.tolist(), targets.tolist())
        ],
        dtype=bool,
    )
    anchors_keep = anchors[keep]
    targets_keep = targets[keep]
    target_full_keep = np.asarray(
        [catalog_index[int(t)] for t in targets_keep.tolist()], dtype=np.int64
    )
    print(
        f"[exp5] events={len(anchors_keep)} (dropped {int(len(anchors)-len(anchors_keep))}) "
        f"catalog={len(catalog_ids)}",
        flush=True,
    )
    # Untrained ViewFusion reference (same seed for both geometric distance views).
    torch.manual_seed(2026)
    untrained = M.ViewFusion().to(DEVICE)
    views_t = [torch.as_tensor(v, dtype=torch.float32, device=DEVICE) for v in views]
    valid_t = [torch.as_tensor(v, dtype=torch.bool, device=DEVICE) for v in valid]
    with torch.no_grad():
        untrained_fused, _ = untrained(views_t, valid_t)
        untrained_np = untrained_fused.detach().cpu().numpy().astype(np.float32)
    results: dict[str, Any] = {
        "experiment": "exp5_ranking_supervision_structure_learning",
        "dataset": "Amazon-2018 Instruments",
        "device": DEVICE,
        "reference_tree": str(REFERENCE_TREE.relative_to(C.REPO_ROOT)),
        "support_min_out_degree": SUPPORT_MIN,
        "n_support_items": int(len(support_items)),
        "n_support_pairs": int(len(support_items) * (len(support_items) - 1) // 2),
        "n_training_events": int(len(anchors_keep)),
        "n_catalog": int(len(catalog_ids)),
        "epochs": DYNAMIC_EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "candidate_weight_decay": CANDIDATE_WEIGHT_DECAY,
        "train_seeds": list(TRAIN_SEEDS),
        "view_build_seconds": view_build_s,
        "view_stats": view_stats,
        "untrained_reference": {},
        "models": [],
        "comparison": {},
    }
    untrained_valid = np.logical_or.reduce(valid)
    for geom in GEOMETRIES:
        if np.any(~untrained_valid[support_items]):
            raise RuntimeError("support set contains item with no valid view")
        D_un = _model_distance_matrix(untrained_np, support_items, geom)
        results["untrained_reference"][geom] = {
            "relation_metrics": _relation_metrics(D_un, D_pred),
        }
    for seed in TRAIN_SEEDS:
        for geom in GEOMETRIES:
            print(
                f"[exp5] training geometry={geom} seed={seed}", flush=True
            )
            trained = _train_fusion_geometry(
                M,
                geometry=geom,
                views=views,
                valid=valid,
                anchors=anchors_keep,
                targets=targets_keep,
                catalog_ids=catalog_ids,
                target_full=target_full_keep,
                seed=int(seed),
            )
            fused = trained.pop("fused")
            item_valid = trained.pop("item_valid")
            if np.any(~item_valid[support_items]):
                raise RuntimeError("trained support item has invalid view")
            D_model = _model_distance_matrix(fused, support_items, geom)
            relation = _relation_metrics(D_model, D_pred)
            heldout = {}
            index_support = {
                int(item): row for row, item in enumerate(support_items)
            }
            for split, (a_arr, t_arr) in {
                "valid": C.load_heldout_events(C.VALID_PATH),
                "test": C.load_heldout_events(C.TEST_PATH),
            }.items():
                base = C.heldout_pair_separation(
                    D_model,
                    support_items,
                    a_arr,
                    t_arr,
                    threshold_for_density=0.95,
                    bootstrap_samples=1000,
                    seed=C.SEED,
                )
                unique_pairs = []
                seen = set()
                for anchor, target in zip(a_arr.tolist(), t_arr.tolist()):
                    i = index_support.get(int(anchor))
                    j = index_support.get(int(target))
                    if i is not None and j is not None and i != j:
                        if (i, j) not in seen:
                            seen.add((i, j))
                            unique_pairs.append((i, j))
                row_pairs = np.asarray(unique_pairs, dtype=np.int64)
                row_rank = np.asarray(
                    [
                        np.mean(
                            np.delete(D_model[i], [i, j]) < D_model[i, j]
                        )
                        for i, j in unique_pairs
                    ],
                    dtype=np.float64,
                )
                other_means = np.asarray(
                    [
                        (D_model[i].sum() - D_model[i, j]) / max(len(support_items) - 2, 1)
                        for i, j in unique_pairs
                    ],
                    dtype=np.float64,
                )
                pair_ds = D_model[row_pairs[:, 0], row_pairs[:, 1]]
                relative_gap = (other_means - pair_ds) / np.maximum(other_means, 1e-12)
                heldout[split] = {
                    **base,
                    "mean_row_rank_percentile": float(row_rank.mean()),
                    "mean_relative_local_gap": float(relative_gap.mean()),
                }
            # Store support distance matrix for paired comparison later.
            d_key = f"seed{seed}_{geom}"
            results.setdefault("_support_distances", {})[d_key] = D_model
            trained["relation_metrics"] = relation
            trained["heldout_pair_separation"] = heldout
            trained["distance_key"] = d_key
            results["models"].append(trained)
            print(
                f"[exp5] done {geom} seed={seed}: "
                f"train_top1={trained['training_top']['top1']:.4f} "
                f"relation_spearman={relation['spearman']:.4f} "
                f"relation_r2={relation['linear_r2']:.4f}",
                flush=True,
            )
    # Paired held-out comparisons per seed.
    for seed in TRAIN_SEEDS:
        D_E = results["_support_distances"].pop(f"seed{seed}_Euclidean")
        D_H = results["_support_distances"].pop(f"seed{seed}_Hyperbolic")
        results["comparison"][f"seed{seed}"] = {}
        for split, (a_arr, t_arr) in {
            "valid": C.load_heldout_events(C.VALID_PATH),
            "test": C.load_heldout_events(C.TEST_PATH),
        }.items():
            results["comparison"][f"seed{seed}"][split] = (
                _paired_heldout_difference(
                    D_E,
                    D_H,
                    support_items,
                    a_arr,
                    t_arr,
                    bootstrap_samples=1000,
                    seed=seed,
                )
            )
    results.pop("_support_distances", None)
    results["runtime_seconds"] = float(time.time() - started)
    OUTPUT_JSON.write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[exp5] wrote {OUTPUT_JSON} in {results['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
