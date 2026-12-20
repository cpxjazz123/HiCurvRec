#!/usr/bin/env python3.10
"""Experiment 4: source of hyperbolic representation advantage.

Compare Euclidean vs Lorentz hyperbolic embedding fidelity on:
  1. real empirical prediction distance matrix D_pred;
  2. target-shuffled transition null matrices (same source out-degree and
     global target marginal, no source-specific predictive structure);
  3. distance-value permutation null matrices (same empirical distance
     histogram / concentration, random assignment to item pairs);
  4. Dirichlet-smoothed real distance matrix (mu=20).

Also check real-matrix robustness across support thresholds (out-degree >= 20
and >= 100) and multiple initialization seeds. All geometry fitting uses the
same full-batch Adam recipe and shared initialization per (seed, dimension).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from tools.research.prediction_geometry import core as C
from tools.research.prediction_geometry import experiment2 as E


OUTPUT_DIR = C.REPO_ROOT / "results" / "research" / "prediction_geometry"
OUTPUT_JSON = OUTPUT_DIR / "experiment4_results.json"
PARTIAL_JSON = OUTPUT_DIR / "experiment4_partial.json"

PRIMARY_SUPPORT_MIN = 50
DIMS = (8, 16, 32, 64)
GEOMETRIES = ("Euclidean", "Hyperbolic")
STEPS = 1500
LEARNING_RATE = 0.02
MIN_LR_RATIO = 0.05
INIT_STD_FACTOR = 1.0
SMOOTH_MU = 20.0
PRIMARY_TRAIN_SEEDS = (2026, 2027, 2028)
NULL_REPLICATES = 3
NULL_TRAIN_SEEDS = (2026, 2027)
TRANSITION_NULL_SEED_BASE = 4100
PERMUTATION_NULL_SEED_BASE = 4200
SUPPORT_SENSITIVITY = {
    20: {"dims": (8, 32), "train_seeds": (2026, 2027)},
    100: {"dims": (8, 32), "train_seeds": (2026, 2027)},
}
TORCH_THREADS = 4
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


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


def _distance_stats(D: np.ndarray) -> dict[str, float]:
    n = D.shape[0]
    values = D[np.triu_indices(n, 1)].astype(np.float64)
    return {
        "n_items": int(n),
        "n_pairs": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "q33": float(np.quantile(values, 1.0 / 3.0)),
        "q66": float(np.quantile(values, 2.0 / 3.0)),
        "fraction_at_one": float(np.mean(values >= 1.0 - 1e-7)),
        "unique_values_rounded_4": int(len(np.unique(np.round(values, 4)))),
    }


def _target_bands(D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    n = D.shape[0]
    iu, ju = np.triu_indices(n, 1)
    values = D[iu, ju].astype(np.float64)
    lower = float(np.quantile(values, 1.0 / 3.0))
    upper = float(np.quantile(values, 2.0 / 3.0))
    fine = values <= lower
    medium = (values > lower) & (values <= upper)
    coarse = values > upper
    return values, fine, medium, coarse, lower, upper


def _distance_permutation_matrix(
    D: np.ndarray, seed: int
) -> np.ndarray:
    n = D.shape[0]
    iu, ju = np.triu_indices(n, 1)
    values = D[iu, ju].astype(np.float32)
    rng = np.random.default_rng(int(seed))
    shuffled = values[rng.permutation(len(values))]
    out = np.zeros_like(D, dtype=np.float32)
    out[iu, ju] = shuffled
    out[ju, iu] = shuffled
    return out


def _smoothed_distance_matrix(
    items: np.ndarray,
    pair_counts,
    in_degree,
    total_transitions: int,
    mu: float,
) -> np.ndarray:
    global_marginal = np.zeros(C.N_ITEMS, dtype=np.float64)
    for target_item, count in in_degree.items():
        global_marginal[int(target_item)] = float(count) / float(total_transitions)
    P = C.smoothed_probability_matrix(items, pair_counts, global_marginal, mu)
    return C.jsd_distance_matrix_from_dense(P)


def _train_embedding(
    geometry: str,
    dim: int,
    raw_initial: np.ndarray,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    target_t: torch.Tensor,
    target_np: np.ndarray,
) -> dict[str, Any]:
    torch.manual_seed(int(SEED))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(SEED))
    raw = torch.nn.Parameter(
        torch.tensor(raw_initial, dtype=torch.float32, device=DEVICE)
    )
    idx_i = idx_i.to(DEVICE)
    idx_j = idx_j.to(DEVICE)
    target_t = target_t.to(DEVICE)
    with torch.no_grad():
        initial_d = E.pair_distances_from_params(raw, geometry, idx_i, idx_j)
        initial_scale = float(
            np.mean(target_np) / max(float(initial_d.mean().item()), 1e-8)
        )
        initial_scale_t = torch.exp(
            torch.tensor(math.log(initial_scale), dtype=torch.float32, device=DEVICE)
        )
        initial_pred = initial_scale_t * initial_d
        initial_loss = float(
            torch.mean((initial_pred - target_t) ** 2).item()
        )
    log_scale = torch.nn.Parameter(
        torch.tensor(math.log(initial_scale), dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.Adam([raw, log_scale], lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=STEPS, eta_min=LEARNING_RATE * MIN_LR_RATIO
    )
    started = time.time()
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        distance = E.pair_distances_from_params(raw, geometry, idx_i, idx_j)
        predicted = torch.exp(log_scale) * distance
        loss = torch.mean((predicted - target_t) ** 2)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(
                f"non-finite loss geometry={geometry} dim={dim} step={step}"
            )
        loss.backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        final_pred = (
            torch.exp(log_scale)
            * E.pair_distances_from_params(raw, geometry, idx_i, idx_j)
        ).detach().cpu().numpy().astype(np.float64)
        scale = float(torch.exp(log_scale).item())
        radial = (
            torch.sqrt((raw * raw).sum(dim=1) + 1e-12).detach().cpu().numpy()
        )
    final_loss = float(np.mean((final_pred - target_np) ** 2))
    rms_target = float(np.sqrt(np.mean(target_np ** 2)))
    return {
        "geometry": geometry,
        "dim": int(dim),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "relative_rmse": float(math.sqrt(final_loss) / max(rms_target, 1e-30)),
        "prediction": final_pred,
        "learned_scale": scale,
        "radial_norm_median": float(np.median(radial)),
        "runtime_seconds": float(time.time() - started),
    }


SEED = 2026


def _evaluate_target_models(
    *,
    condition: str,
    target_id: str,
    replicate: int | None,
    train_seed: int,
    dim: int,
    D: np.ndarray,
    raw_initial: np.ndarray,
) -> list[dict[str, Any]]:
    n = D.shape[0]
    iu, ju = np.triu_indices(n, 1)
    target_values, fine_mask, medium_mask, coarse_mask, lower, upper = _target_bands(D)
    idx_i = torch.as_tensor(iu, dtype=torch.long)
    idx_j = torch.as_tensor(ju, dtype=torch.long)
    target_t = torch.as_tensor(target_values, dtype=torch.float32)
    records: list[dict[str, Any]] = []
    for geometry in GEOMETRIES:
        result = _train_embedding(
            geometry,
            dim,
            raw_initial,
            idx_i,
            idx_j,
            target_t,
            target_values,
        )
        pred = result.pop("prediction")
        bands = {
            "fine": fine_mask,
            "medium": medium_mask,
            "coarse": coarse_mask,
        }
        band_metrics = {}
        for name, mask in bands.items():
            p = pred[mask]
            t = target_values[mask]
            band_metrics[name] = {
                "n_pairs": int(mask.sum()),
                "relative_rmse": float(
                    math.sqrt(np.mean((p - t) ** 2))
                    / max(float(np.sqrt(np.mean(t ** 2))), 1e-30)
                ),
                "mean_target": float(t.mean()),
                "mean_predicted": float(p.mean()),
            }
        record = {
            **result,
            "condition": condition,
            "target_id": target_id,
            "replicate": replicate,
            "train_seed": int(train_seed),
            "target_band_thresholds": [lower, upper],
            "band_relative_rmse": band_metrics,
            "pearson": float(pearsonr(pred, target_values).statistic),
            "spearman": float(spearmanr(pred, target_values).statistic),
            "mean_bias": float(np.mean(pred - target_values)),
        }
        records.append(record)
    return records


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    # Pair Euclidean and Hyperbolic records by target_id/dim/train_seed.
    grouped: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for record in records:
        key = (record["condition"], record["target_id"], record["dim"])
        grouped.setdefault(key, {}).setdefault(
            record["geometry"], {}
        ).setdefault(str(record["train_seed"]), record)
    summary: dict[str, Any] = {}
    for condition in sorted({r["condition"] for r in records}):
        summary[condition] = {}
        for dim in sorted({r["dim"] for r in records}):
            e_vals: list[float] = []
            h_vals: list[float] = []
            advantages: list[float] = []
            ratios: list[float] = []
            band_advantages: dict[str, list[float]] = {
                "fine": [], "medium": [], "coarse": []
            }
            for (cond, target_id, d), pair in grouped.items():
                if cond != condition or d != dim:
                    continue
                if "Euclidean" not in pair or "Hyperbolic" not in pair:
                    continue
                for seed in sorted(set(pair["Euclidean"]) & set(pair["Hyperbolic"])):
                    e_rec = pair["Euclidean"][seed]
                    h_rec = pair["Hyperbolic"][seed]
                    e = float(e_rec["relative_rmse"])
                    h = float(h_rec["relative_rmse"])
                    e_vals.append(e)
                    h_vals.append(h)
                    advantages.append(e - h)
                    ratios.append(e / h if h > 1e-12 else float("nan"))
                    for band in ("fine", "medium", "coarse"):
                        band_advantages[band].append(
                            float(
                                e_rec["band_relative_rmse"][band]["relative_rmse"]
                                - h_rec["band_relative_rmse"][band]["relative_rmse"]
                            )
                        )
            if not e_vals:
                continue

            def stats(values: list[float]) -> dict[str, float]:
                arr = np.asarray(values, dtype=np.float64)
                return {
                    "n": int(len(arr)),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                }

            summary[condition][str(dim)] = {
                "n_pairs": int(len(e_vals)),
                "euclidean_relative_rmse": stats(e_vals),
                "hyperbolic_relative_rmse": stats(h_vals),
                "hyperbolic_advantage_E_minus_H": stats(advantages),
                "ratio_E_over_H": stats(ratios),
                "band_advantage_E_minus_H": {
                    band: stats(values)
                    for band, values in band_advantages.items()
                },
            }
    return summary


def _make_main_targets(
    items: np.ndarray,
    pair_counts,
    src: np.ndarray,
    dst: np.ndarray,
    in_degree,
    total_transitions: int,
    D_real: np.ndarray,
) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    targets.append(
        {
            "condition": "real_raw",
            "target_id": "real_raw",
            "replicate": 0,
            "D": D_real,
            "train_seeds": PRIMARY_TRAIN_SEEDS,
        }
    )
    D_smooth = _smoothed_distance_matrix(
        items, pair_counts, in_degree, total_transitions, SMOOTH_MU
    )
    targets.append(
        {
            "condition": "smoothed_mu20",
            "target_id": "smoothed_mu20",
            "replicate": 0,
            "D": D_smooth,
            "train_seeds": PRIMARY_TRAIN_SEEDS,
        }
    )
    for rep in range(1, NULL_REPLICATES + 1):
        counts = C.null_shuffled_counts(
            src, dst, TRANSITION_NULL_SEED_BASE + rep
        )
        D_null = C.jsd_distance_matrix(items, counts)
        targets.append(
            {
                "condition": "transition_shuffle_null",
                "target_id": f"transition_shuffle_null_rep{rep}",
                "replicate": rep,
                "D": D_null,
                "train_seeds": NULL_TRAIN_SEEDS,
            }
        )
    for rep in range(1, NULL_REPLICATES + 1):
        D_perm = _distance_permutation_matrix(
            D_real, PERMUTATION_NULL_SEED_BASE + rep
        )
        targets.append(
            {
                "condition": "distance_permutation_null",
                "target_id": f"distance_permutation_null_rep{rep}",
                "replicate": rep,
                "D": D_perm,
                "train_seeds": NULL_TRAIN_SEEDS,
            }
        )
    return targets


def _save_progress(payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PARTIAL_JSON.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(TORCH_THREADS)
    started = time.time()
    print(
        f"[exp4] device={DEVICE} dims={DIMS} steps={STEPS} lr={LEARNING_RATE}",
        flush=True,
    )
    events = C.load_training_events()
    src, dst, _users = C.extract_transitions(events)
    pair_counts, out_degree, in_degree = C.count_transitions(src, dst)
    items = C.support_items(out_degree, PRIMARY_SUPPORT_MIN)
    D_real = C.jsd_distance_matrix(items, pair_counts)
    targets = _make_main_targets(
        items, pair_counts, src, dst, in_degree, len(src), D_real
    )
    target_stats = {
        target["target_id"]: _distance_stats(target["D"]) for target in targets
    }
    results: dict[str, Any] = {
        "experiment": "exp4_hyperbolic_advantage_source_analysis",
        "dataset": "Amazon-2018 Instruments",
        "device": DEVICE,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "min_lr_ratio": MIN_LR_RATIO,
        "init_std_factor": INIT_STD_FACTOR,
        "dims": list(DIMS),
        "primary_support_min_out_degree": PRIMARY_SUPPORT_MIN,
        "n_items_primary": int(len(items)),
        "n_pairs_primary": int(len(items) * (len(items) - 1) // 2),
        "smooth_mu": SMOOTH_MU,
        "null_replicates": NULL_REPLICATES,
        "null_train_seeds": list(NULL_TRAIN_SEEDS),
        "primary_train_seeds": list(PRIMARY_TRAIN_SEEDS),
        "support_sensitivity_config": {
            str(k): v for k, v in SUPPORT_SENSITIVITY.items()
        },
        "target_distance_stats": target_stats,
        "records": [],
        "support_sensitivity": {},
    }
    print("[exp4] target matrices ready", flush=True)
    for target in targets:
        condition = target["condition"]
        target_id = target["target_id"]
        D = target["D"]
        for dim in DIMS:
            for seed in target["train_seeds"]:
                raw_rng = np.random.default_rng(int(seed) + 1000 + int(dim))
                raw_initial = raw_rng.normal(
                    size=(len(items), dim),
                    scale=INIT_STD_FACTOR / math.sqrt(dim),
                ).astype(np.float32)
                records = _evaluate_target_models(
                    condition=condition,
                    target_id=target_id,
                    replicate=target["replicate"],
                    train_seed=int(seed),
                    dim=int(dim),
                    D=D,
                    raw_initial=raw_initial,
                )
                results["records"].extend(records)
                e_val = records[0]["relative_rmse"]
                h_val = records[1]["relative_rmse"]
                print(
                    f"[exp4] {condition} rep={target['replicate']} dim={dim} "
                    f"seed={seed} E={e_val:.4f} H={h_val:.4f} "
                    f"adv={e_val - h_val:+.4f}",
                    flush=True,
                )
                if len(results["records"]) % 24 == 0:
                    results["runtime_seconds_so_far"] = float(time.time() - started)
                    _save_progress(results)
    # Support-threshold sensitivity on real raw empirical D_pred.
    for support_min, config in SUPPORT_SENSITIVITY.items():
        sup_items = C.support_items(out_degree, support_min)
        D_sup = C.jsd_distance_matrix(sup_items, pair_counts)
        sup_records: list[dict[str, Any]] = []
        for dim in config["dims"]:
            for seed in config["train_seeds"]:
                raw_rng = np.random.default_rng(int(seed) + 1000 + int(dim))
                raw_initial = raw_rng.normal(
                    size=(len(sup_items), dim),
                    scale=INIT_STD_FACTOR / math.sqrt(dim),
                ).astype(np.float32)
                recs = _evaluate_target_models(
                    condition=f"real_support_ge_{support_min}",
                    target_id=f"real_support_ge_{support_min}",
                    replicate=0,
                    train_seed=int(seed),
                    dim=int(dim),
                    D=D_sup,
                    raw_initial=raw_initial,
                )
                sup_records.extend(recs)
                print(
                    f"[exp4] support>={support_min} dim={dim} seed={seed} "
                    f"E={recs[0]['relative_rmse']:.4f} "
                    f"H={recs[1]['relative_rmse']:.4f}",
                    flush=True,
                )
        results["support_sensitivity"][str(support_min)] = {
            "n_items": int(len(sup_items)),
            "n_pairs": int(len(sup_items) * (len(sup_items) - 1) // 2),
            "target_distance_stats": _distance_stats(D_sup),
            "records": sup_records,
            "summary": _aggregate(sup_records),
        }
        results["runtime_seconds_so_far"] = float(time.time() - started)
        _save_progress(results)
    results["comparison"] = _aggregate(results["records"])
    results["runtime_seconds"] = float(time.time() - started)
    OUTPUT_JSON.write_text(
        json.dumps(_jsonable(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[exp4] wrote {OUTPUT_JSON} in {results['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
