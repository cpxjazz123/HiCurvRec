#!/usr/bin/env python3.10
"""Experiment 2: Euclidean vs hyperbolic distance-geometry distortion sweep.

Common supervision target: D_pred = sqrt(JS(P_i, P_j)) from Experiment 1 on the
primary high-support item set (out-degree >= 50). In this representational
fidelity experiment all unordered item pairs are used in the objective:

    L = mean_{i<j} (a * d_X(z_i, z_j) - D_pred(i, j))^2.

Euclidean and hyperbolic (Lorentz, curvature -1) embeddings are trained with
the same initialization, optimizer, schedule and learned global scale a. The
reported fine/medium/coarse/overall distortions are relative RMSE values over
all unordered pairs, split by target-distance tertiles.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr

from tools.research.prediction_geometry import core as C


OUTPUT_DIR = C.REPO_ROOT / "results" / "research" / "prediction_geometry"
OUTPUT_JSON = OUTPUT_DIR / "experiment2_results.json"

SUPPORT_MIN = 50
DIMS = (8, 16, 32, 64)
GEOMETRIES = ("Euclidean", "Hyperbolic")
STEPS = 1500
LEARNING_RATE = 0.02
MIN_LR_RATIO = 0.05
HISTORY_EVERY = 100
INIT_STD_FACTOR = 1.0
TORCH_THREADS = 4
SEED = C.SEED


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


def exp0_tangent(raw: torch.Tensor) -> torch.Tensor:
    """Map origin tangent coordinates in R^d to the Lorentz hyperboloid.

    Returns x = (cosh(r), sinh(r) * raw/r) in R^{d+1} with curvature -1.
    """
    squared = (raw * raw).sum(dim=1, keepdim=True)
    r = torch.sqrt(squared + 1e-12)
    sinh_over_r = torch.where(
        r > 1e-4,
        torch.sinh(r) / r,
        1.0 + squared / 6.0,
    )
    x0 = torch.cosh(r)
    spatial = sinh_over_r * raw
    return torch.cat([x0, spatial], dim=1)


def pairwise_distance_matrix(raw: torch.Tensor, geometry: str) -> torch.Tensor:
    """Full n x n pairwise distance matrix for Euclidean or Lorentz geometry."""
    if geometry == "Euclidean":
        squared_norm = (raw * raw).sum(dim=1)
        d2 = squared_norm[:, None] + squared_norm[None, :] - 2.0 * (raw @ raw.T)
        D = torch.sqrt(torch.clamp(d2, min=0.0) + 1e-12)
        return D - torch.diag(torch.diag(D))
    if geometry == "Hyperbolic":
        points = exp0_tangent(raw)
        dot = (
            points[:, 0:1] * points[:, 0].unsqueeze(0)
            - points[:, 1:] @ points[:, 1:].T
        )
        D = torch.acosh(torch.clamp(dot, min=1.0 + 1e-7))
        return D - torch.diag(torch.diag(D))
    raise ValueError(f"unknown geometry {geometry!r}")


def pair_distances_from_params(
    raw: torch.Tensor,
    geometry: str,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
) -> torch.Tensor:
    if geometry == "Euclidean":
        diff = raw[idx_i] - raw[idx_j]
        return torch.sqrt((diff * diff).sum(dim=1) + 1e-12)
    if geometry == "Hyperbolic":
        points = exp0_tangent(raw)
        pi = points[idx_i]
        pj = points[idx_j]
        dot = pi[:, 0] * pj[:, 0] - (pi[:, 1:] * pj[:, 1:]).sum(dim=1)
        return torch.acosh(torch.clamp(dot, min=1.0 + 1e-7))
    raise ValueError(f"unknown geometry {geometry!r}")


def relative_rmse(predicted: np.ndarray, target: np.ndarray) -> float:
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    denominator = float(np.sqrt(np.mean(target * target)))
    if denominator <= 0:
        return float("nan")
    return float(np.sqrt(np.mean((predicted - target) ** 2)) / denominator)


def band_thresholds(target_values: np.ndarray) -> tuple[float, float]:
    target_values = np.asarray(target_values, dtype=np.float64)
    return (
        float(np.quantile(target_values, 1.0 / 3.0)),
        float(np.quantile(target_values, 2.0 / 3.0)),
    )


def band_names(
    target_values: np.ndarray, lower: float, upper: float
) -> dict[str, np.ndarray]:
    target_values = np.asarray(target_values, dtype=np.float64)
    return {
        "fine": target_values <= lower,
        "medium": (target_values > lower) & (target_values <= upper),
        "coarse": target_values > upper,
    }


def distortion_by_band(
    predicted: np.ndarray,
    target: np.ndarray,
    lower: float,
    upper: float,
    *,
    names: Sequence[str] = ("fine", "medium", "coarse", "overall"),
) -> dict[str, Any]:
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    masks = band_names(target, lower, upper)
    output: dict[str, Any] = {}
    for name in names:
        mask = (
            np.ones(len(target), dtype=bool)
            if name == "overall"
            else masks[name]
        )
        n = int(mask.sum())
        if n == 0:
            output[name] = {
                "n_pairs": 0,
                "relative_rmse": None,
                "rmse": None,
                "mean_target": None,
                "mean_predicted": None,
            }
            continue
        p = predicted[mask]
        t = target[mask]
        output[name] = {
            "n_pairs": n,
            "relative_rmse": relative_rmse(p, t),
            "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
            "mean_target": float(t.mean()),
            "mean_predicted": float(p.mean()),
        }
    return output


def train_one_embedding(
    geometry: str,
    dim: int,
    n_items: int,
    raw_initial: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_target: np.ndarray,
) -> dict[str, Any]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(TORCH_THREADS)
    raw = torch.nn.Parameter(torch.as_tensor(raw_initial, dtype=torch.float32))
    idx_i = torch.as_tensor(pair_i, dtype=torch.long)
    idx_j = torch.as_tensor(pair_j, dtype=torch.long)
    target = torch.as_tensor(pair_target, dtype=torch.float32)
    with torch.no_grad():
        initial_distance = pair_distances_from_params(raw, geometry, idx_i, idx_j)
        initial_loss = float(
            torch.mean(
                (
                    initial_distance * (float(np.mean(pair_target)) / max(float(initial_distance.mean().item()), 1e-8))
                    - target
                )
                ** 2
            ).item()
        )
        initial_scale = float(
            np.mean(pair_target) / max(float(initial_distance.mean().item()), 1e-8)
        )
    log_scale = torch.nn.Parameter(
        torch.tensor(float(math.log(initial_scale)), dtype=torch.float32)
    )
    optimizer = torch.optim.Adam([raw, log_scale], lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=STEPS, eta_min=LEARNING_RATE * MIN_LR_RATIO
    )
    history: list[dict[str, float]] = []
    started = time.time()
    final_loss = float("nan")
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        distance = pair_distances_from_params(raw, geometry, idx_i, idx_j)
        predicted = torch.exp(log_scale) * distance
        loss = torch.mean((predicted - target) ** 2)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"non-finite loss geometry={geometry} dim={dim} step={step}"
            )
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
        if step == 1 or step % HISTORY_EVERY == 0 or step == STEPS:
            with torch.no_grad():
                current_pred = torch.exp(log_scale) * pair_distances_from_params(
                    raw, geometry, idx_i, idx_j
                )
                current_loss = float(
                    torch.mean((current_pred - target) ** 2).item()
                )
            history.append(
                {
                    "step": int(step),
                    "train_loss": current_loss,
                    "scale": float(torch.exp(log_scale).item()),
                }
            )
    final_loss = float(history[-1]["train_loss"])
    with torch.no_grad():
        raw_best = raw.detach().clone()
        log_scale_best = log_scale.detach().clone()
        full_distance = pairwise_distance_matrix(raw_best, geometry)
        scale = float(torch.exp(log_scale_best).item())
        full_pred = (full_distance * scale).cpu().numpy().astype(np.float64)
        if geometry == "Hyperbolic":
            points = exp0_tangent(raw_best).cpu().numpy()
            radial = np.linalg.norm(raw_best.cpu().numpy(), axis=1)
            lorentz_radial = np.arccosh(np.clip(points[:, 0], 1.0, None))
            radial_stats = {
                "tangent_norm_q10": float(np.quantile(radial, 0.1)),
                "tangent_norm_q50": float(np.quantile(radial, 0.5)),
                "tangent_norm_q90": float(np.quantile(radial, 0.9)),
                "lorentz_radius_q50": float(np.quantile(lorentz_radial, 0.5)),
            }
        else:
            norms = np.linalg.norm(raw_best.cpu().numpy(), axis=1)
            radial_stats = {
                "euclidean_norm_q10": float(np.quantile(norms, 0.1)),
                "euclidean_norm_q50": float(np.quantile(norms, 0.5)),
                "euclidean_norm_q90": float(np.quantile(norms, 0.9)),
            }
    return {
        "geometry": geometry,
        "dim": int(dim),
        "n_items": int(n_items),
        "initial_loss": initial_loss,
        "final_loss": float(final_loss),
        "initial_scale": float(initial_scale),
        "learned_scale": scale,
        "history": history,
        "radial_stats": radial_stats,
        "full_predicted_matrix_shape": list(full_pred.shape),
        "_full_pred": full_pred,
        "runtime_seconds": float(time.time() - started),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("[exp2] building primary D_pred target", flush=True)
    events = C.load_training_events()
    src, dst, _users = C.extract_transitions(events)
    pair_counts, out_degree, _in_degree = C.count_transitions(src, dst)
    items = C.support_items(out_degree, SUPPORT_MIN)
    D = C.jsd_distance_matrix(items, pair_counts)
    n = len(items)
    upper_i, upper_j = np.triu_indices(n, 1)
    pair_target = D[upper_i, upper_j].astype(np.float64)
    lower, upper = band_thresholds(pair_target)
    band_masks = band_names(pair_target, lower, upper)
    band_counts = {name: int(mask.sum()) for name, mask in band_masks.items()}
    print(
        f"[exp2] n_items={n} pairs={len(pair_target)} "
        f"band_thresholds=({lower:.6f},{upper:.6f})",
        flush=True,
    )
    results: dict[str, Any] = {
        "experiment": "exp2_euclidean_vs_hyperbolic_distortion_sweep",
        "dataset": "Amazon-2018 Instruments",
        "seed": SEED,
        "support_min_out_degree": SUPPORT_MIN,
        "n_items": int(n),
        "n_pairs_total": int(len(pair_target)),
        "objective": "mean over all unordered pairs of (a*d_X(i,j) - D_pred(i,j))^2",
        "band_definition": {
            "fine": "target D_pred <= q(1/3) over all unordered pairs",
            "medium": "q(1/3) < target D_pred <= q(2/3)",
            "coarse": "target D_pred > q(2/3)",
            "lower_threshold": lower,
            "upper_threshold": upper,
            "counts_all_pairs": band_counts,
        },
        "training_recipe": {
            "batch": "full unordered-pair set each step",
            "steps": STEPS,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "final_lr_ratio": MIN_LR_RATIO,
            "history_every": HISTORY_EVERY,
            "init_std_factor": INIT_STD_FACTOR,
            "torch_threads": TORCH_THREADS,
            "init": "iid Normal(0, (init_std_factor/sqrt(dim))^2) tangent/raw coordinates, expected squared item norm 1, same raw array for Euclidean and Hyperbolic per dimension",
            "scale": "shared learned positive scalar a=exp(log_scale), initialized from mean target/distance ratio",
        },
        "input_sha256": {"train": C.sha256_file(C.TRAIN_PATH)},
        "models": [],
    }
    for dim in DIMS:
        init_rng = np.random.default_rng(SEED + 1000 + dim)
        raw_initial = init_rng.normal(
            size=(n, dim), scale=INIT_STD_FACTOR / math.sqrt(dim)
        ).astype(np.float32)
        for geometry in GEOMETRIES:
            print(f"[exp2] training geometry={geometry} dim={dim}", flush=True)
            record = train_one_embedding(
                geometry,
                dim,
                n,
                raw_initial,
                upper_i,
                upper_j,
                pair_target,
            )
            full_pred = record.pop("_full_pred")
            all_pred = full_pred[upper_i, upper_j]
            record["all_pairs_distortion"] = distortion_by_band(
                all_pred, pair_target, lower, upper
            )
            record["all_pairs_pearson"] = float(
                np.corrcoef(all_pred, pair_target)[0, 1]
            )
            record["all_pairs_spearman"] = float(
                spearmanr(all_pred, pair_target).statistic
            )
            record["all_pairs_mean_bias"] = float(
                np.mean(all_pred - pair_target)
            )
            results["models"].append(record)
            overall = record["all_pairs_distortion"]["overall"][
                "relative_rmse"
            ]
            print(
                f"[exp2] done {geometry} dim={dim} "
                f"final_loss={record['final_loss']:.6f} "
                f"overall_rel_rmse={overall:.4f} "
                f"time={record['runtime_seconds']:.1f}s",
                flush=True,
            )
    results["runtime_seconds"] = float(time.time() - started)
    table: dict[str, Any] = {}
    for dim in DIMS:
        table[str(dim)] = {}
        for geometry in GEOMETRIES:
            match = [
                m
                for m in results["models"]
                if m["dim"] == dim and m["geometry"] == geometry
            ][0]
            table[str(dim)][geometry] = {
                key: match["all_pairs_distortion"][key]["relative_rmse"]
                for key in ("fine", "medium", "coarse", "overall")
            }
    results["comparison_table_all_pairs_relative_rmse"] = table
    OUTPUT_JSON.write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[exp2] wrote {OUTPUT_JSON} in {results['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
