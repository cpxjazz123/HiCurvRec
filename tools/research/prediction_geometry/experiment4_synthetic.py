#!/usr/bin/env python3.10
"""Experiment 4 supplement: synthetic near-equidistant dispersion sweep.

For random symmetric distance matrices D_ij = mean + sigma * noise_ij (mean=1,
independent noise per unordered pair), compare Euclidean vs hyperbolic
representation fidelity at dimensions 8 and 32. This directly tests whether
the hyperbolic advantage grows as the target distance matrix becomes more
concentrated around a common distance.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch

from tools.research.prediction_geometry import core as C
from tools.research.prediction_geometry import experiment2 as E
from tools.research.prediction_geometry import experiment4 as X


OUTPUT_DIR = C.REPO_ROOT / "results" / "research" / "prediction_geometry"
OUTPUT_JSON = OUTPUT_DIR / "experiment4_synthetic_results.json"

N_ITEMS = 362
DISPERSIONS = (0.01, 0.025, 0.05, 0.10, 0.20)
DIMS = (8, 32)
TRAIN_SEEDS = (2026, 2027)
GEOMETRIES = ("Euclidean", "Hyperbolic")


def _jsonable(value):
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


def _synthetic_matrix(sigma: float, seed: int) -> np.ndarray:
    n = N_ITEMS
    iu, ju = np.triu_indices(n, 1)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(size=len(iu)).astype(np.float32)
    values = np.clip(1.0 + float(sigma) * noise, 0.05, None)
    D = np.zeros((n, n), dtype=np.float32)
    D[iu, ju] = values
    D[ju, iu] = values
    return D


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(X.TORCH_THREADS)
    started = time.time()
    records = []
    for sigma_index, sigma in enumerate(DISPERSIONS):
        D = _synthetic_matrix(sigma, 7000 + sigma_index)
        iu, ju = np.triu_indices(N_ITEMS, 1)
        target_values = D[iu, ju].astype(np.float64)
        idx_i = torch.as_tensor(iu, dtype=torch.long)
        idx_j = torch.as_tensor(ju, dtype=torch.long)
        target_t = torch.as_tensor(target_values, dtype=torch.float32)
        for dim in DIMS:
            for seed in TRAIN_SEEDS:
                raw_rng = np.random.default_rng(int(seed) + 1000 + int(dim))
                raw_initial = raw_rng.normal(
                    size=(N_ITEMS, dim),
                    scale=X.INIT_STD_FACTOR / math.sqrt(dim),
                ).astype(np.float32)
                e_val = None
                h_val = None
                for geometry in GEOMETRIES:
                    result = X._train_embedding(
                        geometry,
                        int(dim),
                        raw_initial,
                        idx_i,
                        idx_j,
                        target_t,
                        target_values,
                    )
                    result.pop("prediction")
                    record = {
                        **result,
                        "sigma": float(sigma),
                        "target_mean": float(target_values.mean()),
                        "target_std": float(target_values.std()),
                        "target_cv": float(
                            target_values.std() / target_values.mean()
                        ),
                        "train_seed": int(seed),
                    }
                    records.append(record)
                    if geometry == "Euclidean":
                        e_val = record["relative_rmse"]
                    else:
                        h_val = record["relative_rmse"]
                print(
                    f"[exp4-syn] sigma={sigma:.3f} dim={dim} seed={seed} "
                    f"E={e_val:.4f} H={h_val:.4f} adv={e_val - h_val:+.4f}",
                    flush=True,
                )
    summary = {}
    for sigma in DISPERSIONS:
        summary[str(sigma)] = {}
        for dim in DIMS:
            subset = [
                r
                for r in records
                if r["sigma"] == sigma and r["dim"] == dim
            ]
            by_seed = {}
            for r in subset:
                by_seed.setdefault((r["train_seed"], r["dim"]), {})[
                    r["geometry"]
                ] = r
            e_vals = []
            h_vals = []
            adv = []
            for pair in by_seed.values():
                if "Euclidean" in pair and "Hyperbolic" in pair:
                    e = pair["Euclidean"]["relative_rmse"]
                    h = pair["Hyperbolic"]["relative_rmse"]
                    e_vals.append(e)
                    h_vals.append(h)
                    adv.append(e - h)
            summary[str(sigma)][str(dim)] = {
                "n": len(adv),
                "euclidean_relative_rmse_mean": float(np.mean(e_vals)),
                "euclidean_relative_rmse_std": float(np.std(e_vals)),
                "hyperbolic_relative_rmse_mean": float(np.mean(h_vals)),
                "hyperbolic_relative_rmse_std": float(np.std(h_vals)),
                "advantage_mean": float(np.mean(adv)),
                "advantage_std": float(np.std(adv)),
                "ratio_mean": float(
                    np.mean(
                        [
                            e / h
                            for e, h in zip(e_vals, h_vals)
                            if h > 1e-12
                        ]
                    )
                ),
            }
    payload = {
        "experiment": "exp4_synthetic_near_equidistant_dispersion",
        "n_items": N_ITEMS,
        "n_pairs": int(N_ITEMS * (N_ITEMS - 1) // 2),
        "dispersions": list(DISPERSIONS),
        "dims": list(DIMS),
        "train_seeds": list(TRAIN_SEEDS),
        "summary": summary,
        "records": records,
        "runtime_seconds": float(time.time() - started),
    }
    OUTPUT_JSON.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[exp4-syn] wrote {OUTPUT_JSON} in {payload['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
