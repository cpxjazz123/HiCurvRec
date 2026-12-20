#!/usr/bin/env python3
"""RQ3 Experiment 2: Euclidean vs hyperbolic multi-granular relation geometry."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from tools.research.rq3_hyperbolic_geometry import (
    expmap0,
    logmap0,
    lorentz_distance_tangent_matrix,
)


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


REPO = repo_root()
OUT_DIR = REPO / "results" / "research" / "rq3_hyperbolic"
CLUSTER_PATH = OUT_DIR / "exp1_clusters.npz"
EUCLID_TARGET = REPO / "results/research/motifgraphsid/motifgraphsid_target_v3.npz"
HYPER_TARGET = OUT_DIR / "rq3_hyperbolic_target.npz"
HYPER_STATS = OUT_DIR / "rq3_hyperbolic_target_stats.json"
NEIGHBOR_K = 10
SAMPLE_PAIRS = 100000
SAMPLE_SPEARMAN = 300000
SPLIT_SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relation_metrics(
    values: np.ndarray,
    masks: dict[str, np.ndarray],
    rng: np.random.Generator,
    global_mean: float,
) -> dict:
    masks_used = {}
    out = {}
    for class_name, mask in masks.items():
        class_indices = np.flatnonzero(mask)
        if class_indices.size == 0:
            out[class_name] = {
                "n_pairs": 0, "mean_raw": None, "mean_normalized": None,
                "std_raw": None, "sample": np.zeros(0, dtype=np.float64),
            }
            masks_used[class_name] = np.zeros(0, dtype=np.int64)
            continue
        class_values = values[class_indices]
        if class_indices.size > SAMPLE_PAIRS:
            sampled_local = rng.choice(
                class_indices.size, size=SAMPLE_PAIRS, replace=False
            )
            sample = class_values[sampled_local]
            sample_positions = class_indices[sampled_local]
        else:
            sample = class_values
            sample_positions = class_indices
        out[class_name] = {
            "n_pairs": int(class_indices.size),
            "mean_raw": float(class_values.mean()),
            "mean_normalized": float(class_values.mean() / global_mean),
            "median_raw": float(np.median(class_values)),
            "std_raw": float(class_values.std()),
            "sample": sample,
        }
        masks_used[class_name] = sample_positions
    for class_name in list(out):
        # Convert per-class sample values into arrays reused for cross-space
        # comparisons by aligning on sampled positions below in main.
        out[class_name]["mean_normalized"] = (
            out[class_name]["mean_raw"] / global_mean
            if out[class_name]["mean_raw"] is not None else None
        )
    return out


def ordering_statistics(samples: dict[str, np.ndarray]) -> dict:
    fine = samples.get("fine_same", np.zeros(0))
    coarse = samples.get("coarse_same_cross_fine", np.zeros(0))
    inter = samples.get("inter_coarse", np.zeros(0))

    def prob_less(left: np.ndarray, right: np.ndarray) -> float | None:
        if left.size == 0 or right.size == 0:
            return None
        sorted_right = np.sort(right)
        counts = np.searchsorted(sorted_right, left, side="right")
        return float((right.size - counts).sum() / (left.size * right.size))

    def mean_comparison(left: np.ndarray, right: np.ndarray) -> float | None:
        if left.size == 0 or right.size == 0:
            return None
        return float(np.mean(left < right))

    n_joint = min(fine.size, coarse.size, inter.size, SAMPLE_PAIRS)
    if n_joint > 0:
        joint = float(
            np.mean((fine[:n_joint] < coarse[:n_joint]) & (coarse[:n_joint] < inter[:n_joint]))
        )
    else:
        joint = None
    return {
        "prob_fine_less_than_coarse": prob_less(fine, coarse),
        "prob_coarse_less_than_inter": prob_less(coarse, inter),
        "prob_fine_less_than_inter": prob_less(fine, inter),
        "prob_joint_triple_order": joint,
        "sampled_pair_counts": {"fine": int(fine.size), "coarse": int(coarse.size),
                                "inter": int(inter.size)},
    }


def neighbor_purity(distance: np.ndarray, labels: np.ndarray, k: int = NEIGHBOR_K) -> float:
    work = distance.copy()
    np.fill_diagonal(work, np.inf)
    neighbors = np.argpartition(work, kth=k - 1, axis=1)[:, :k]
    same = labels[neighbors] == labels[:, None]
    return float(same.mean())


def neighbor_overlap(
    distance_a: np.ndarray, distance_b: np.ndarray, k: int = NEIGHBOR_K
) -> float:
    wa = distance_a.copy()
    wb = distance_b.copy()
    np.fill_diagonal(wa, np.inf)
    np.fill_diagonal(wb, np.inf)
    na = np.argpartition(wa, kth=k - 1, axis=1)[:, :k]
    nb = np.argpartition(wb, kth=k - 1, axis=1)[:, :k]
    overlap = 0
    for row_a, row_b in zip(na, nb):
        overlap += len(set(row_a.tolist()) & set(row_b.tolist()))
    return float(overlap / (na.shape[0] * k))


def analyze_space(
    name: str,
    distance: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    labels: np.ndarray,
    thresholds,
) -> dict:
    n = distance.shape[0]
    values = distance[pair_i, pair_j].astype(np.float64)
    global_mean = float(values.mean())
    levels = []
    rng = np.random.default_rng(SPLIT_SEED)
    for level in range(1, len(thresholds)):
        coarse = labels[level - 1]
        fine = labels[level]
        ci, cj = coarse[pair_i], coarse[pair_j]
        fi, fj = fine[pair_i], fine[pair_j]
        same_fine = fi == fj
        same_coarse = ci == cj
        masks = {
            "fine_same": same_fine,
            "coarse_same_cross_fine": same_coarse & ~same_fine,
            "inter_coarse": ~same_coarse,
        }
        stats = relation_metrics(values, masks, np.random.default_rng(SPLIT_SEED + level), global_mean)
        samples = {key: stats[key].pop("sample") for key in stats}
        order = ordering_statistics(samples)
        fine_mean = stats["fine_same"]["mean_raw"]
        coarse_mean = stats["coarse_same_cross_fine"]["mean_raw"]
        inter_mean = stats["inter_coarse"]["mean_raw"]
        ordering_holds = (
            bool(fine_mean < coarse_mean < inter_mean)
            if None not in (fine_mean, coarse_mean, inter_mean) else None
        )
        levels.append({
            "level": int(level),
            "coarse_threshold": float(thresholds[level - 1]),
            "fine_threshold": float(thresholds[level]),
            "distance_means_raw": {key: stats[key]["mean_raw"] for key in stats},
            "distance_means_normalized": {
                key: stats[key]["mean_normalized"] for key in stats
            },
            "distance_std_raw": {key: stats[key]["std_raw"] for key in stats},
            "pair_counts": {key: stats[key]["n_pairs"] for key in stats},
            "ideally_ordered": ordering_holds,
            "ordering_statistics": order,
            "coarse_neighbor_purity_at_10": neighbor_purity(distance, coarse),
            "fine_neighbor_purity_at_10": neighbor_purity(distance, fine),
        })
    return {
        "space": name,
        "reference_items": int(n),
        "global_pair_mean_distance": global_mean,
        "levels": levels,
    }


def main() -> None:
    t0 = time.time()
    with np.load(CLUSTER_PATH, allow_pickle=False) as clusters:
        items = np.asarray(clusters["item_ids"], dtype=np.int64)
        labels = np.asarray(clusters["labels"], dtype=np.int32)
        thresholds = np.asarray(clusters["thresholds"], dtype=np.float64)
    n = len(items)
    with np.load(EUCLID_TARGET, allow_pickle=False) as data:
        euclid_valid = np.asarray(data["valid"], dtype=bool)[items]
        euclid = np.asarray(data["coords"], dtype=np.float64)[items]
    with np.load(HYPER_TARGET, allow_pickle=False) as data:
        hyper_valid = np.asarray(data["valid"], dtype=bool)[items]
        hyper_tangent = np.asarray(data["coords"], dtype=np.float64)[items]
    if not euclid_valid.all() or not hyper_valid.all():
        raise RuntimeError("experiment 1 reference items must be valid in both targets")
    if not np.allclose(np.linalg.norm(euclid, axis=1), 1.0, atol=1e-5, rtol=0.0):
        raise RuntimeError("Euclidean reference coordinates are not unit norm")
    if not np.allclose(np.linalg.norm(hyper_tangent, axis=1), 1.0, atol=1e-5, rtol=0.0):
        raise RuntimeError("hyperbolic tangent reference coordinates are not unit norm")

    torch_tangent = torch.from_numpy(hyper_tangent).to(torch.float64)
    hyper_point = expmap0(torch_tangent)
    roundtrip = logmap0(hyper_point)
    roundtrip_max_abs = float((roundtrip - torch_tangent).abs().max().item())
    minkowski = -(hyper_point[:, 0] ** 2) + (hyper_point[:, 1:] ** 2).sum(dim=-1)
    hyperboloid_constraint_max_abs = float((minkowski + 1.0).abs().max().item())
    print(
        f"[exp2] n={n} labels={labels.shape} tangent_roundtrip={roundtrip_max_abs:.3e} "
        f"constraint={hyperboloid_constraint_max_abs:.3e}",
        flush=True,
    )

    d_euclid = cdist(euclid, euclid, metric="euclidean")
    d_hyper = lorentz_distance_tangent_matrix(torch_tangent, torch_tangent).numpy()
    d_tangent = cdist(hyper_tangent, hyper_tangent, metric="euclidean")
    d_hyper = 0.5 * (d_hyper + d_hyper.T)
    np.fill_diagonal(d_hyper, 0.0)
    print(f"[exp2] distance matrices built t={time.time() - t0:.1f}s", flush=True)

    pair_i, pair_j = np.triu_indices(n, k=1)
    euclid_result = analyze_space(
        "euclidean", d_euclid, pair_i, pair_j, labels, thresholds
    )
    hyper_result = analyze_space(
        "hyperbolic", d_hyper, pair_i, pair_j, labels, thresholds
    )
    tangent_result = analyze_space(
        "hyperbolic_tangent_euclidean", d_tangent, pair_i, pair_j, labels, thresholds
    )

    # Tangent-space preservation diagnostic versus the hyperbolic point metric.
    all_hyper_values = d_hyper[pair_i, pair_j]
    all_tangent_values = d_tangent[pair_i, pair_j]
    all_euclid_values = d_euclid[pair_i, pair_j]
    rng = np.random.default_rng(SPLIT_SEED + 93)
    n_pairs = all_hyper_values.size
    if n_pairs > SAMPLE_SPEARMAN:
        sample = rng.choice(n_pairs, size=SAMPLE_SPEARMAN, replace=False)
    else:
        sample = np.arange(n_pairs)
    spearman_hyper_tangent = float(
        spearmanr(all_hyper_values[sample], all_tangent_values[sample]).statistic
    )
    spearman_hyper_euclid = float(
        spearmanr(all_hyper_values[sample], all_euclid_values[sample]).statistic
    )
    spearman_euclid_tangent = float(
        spearmanr(all_euclid_values[sample], all_tangent_values[sample]).statistic
    )
    tangent_overlap = neighbor_overlap(d_hyper, d_tangent)

    euclid_stats = json.loads(
        (REPO / "results/research/motifgraphsid/motifgraphsid_target_v3_stats.json")
        .read_text(encoding="utf-8")
    )
    hyper_stats = json.loads(HYPER_STATS.read_text(encoding="utf-8"))
    report = {
        "schema": "genrec.rq3.experiment2_geometry/1",
        "dataset": "Amazon_2018_Instruments",
        "protocol": {
            "reference_items": int(n),
            "reference_source": "experiment 1 support>=10 items",
            "n_granularity_levels": int(len(thresholds)),
            "coarse_to_fine_jsd_thresholds": [float(x) for x in thresholds],
            "pairs": int(pair_i.size),
            "pair_class_definitions": {
                "fine_same": "same fine cluster at level l (same coarse parent implicitly)",
                "coarse_same_cross_fine": "same coarse cluster at level l-1 but different fine cluster at level l",
                "inter_coarse": "different coarse clusters at level l-1",
            },
            "neighbor_k": int(NEIGHBOR_K),
            "sampled_order_pairs_per_class": int(SAMPLE_PAIRS),
            "normalization": "mean pair distance divided by that space's global reference-pair mean",
            "controls": (
                "Euclidean = frozen v3 ViewFusion target (unit-normalized fused coords, "
                "masked motif attention, full-catalog Euclidean dot-product next-item CE, "
                "500 epochs, batch 2048, seed 42); Hyperbolic = same views/ViewFusion "
                "architecture/dim/events/catalog/optimizer/epochs/seed, only ranking logits "
                "changed to negative curvature-1 Lorentz distance between exp_0(query) and "
                "exp_0(candidate), with self-candidate masked; both target representations "
                "are the origin-tangent item vectors (unit norm)."
            ),
        },
        "targets": {
            "euclidean": {
                "path": "results/research/motifgraphsid/motifgraphsid_target_v3.npz",
                "sha256": sha256(EUCLID_TARGET),
                "stats": euclid_stats,
            },
            "hyperbolic": {
                "path": "results/research/rq3_hyperbolic/rq3_hyperbolic_target.npz",
                "sha256": sha256(HYPER_TARGET),
                "stats": hyper_stats,
            },
        },
        "euclidean": euclid_result,
        "hyperbolic": hyper_result,
        "hyperbolic_tangent": tangent_result,
        "tangent_preservation": {
            "roundtrip_logmap_expmap_max_abs": roundtrip_max_abs,
            "hyperboloid_constraint_max_abs": hyperboloid_constraint_max_abs,
            "spearman_hyperbolic_vs_tangent_euclidean_sample": spearman_hyper_tangent,
            "spearman_hyperbolic_vs_euclidean_sample": spearman_hyper_euclid,
            "spearman_euclidean_vs_tangent_euclidean_sample": spearman_euclid_tangent,
            "top10_neighbor_overlap_hyperbolic_vs_tangent": tangent_overlap,
            "sample_pairs_for_spearman": int(sample.size),
        },
        "elapsed_s": time.time() - t0,
    }
    (OUT_DIR / "exp2_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {}
    for key in ("euclidean", "hyperbolic", "hyperbolic_tangent"):
        levels = report[key]["levels"]
        summary[key] = [
            {
                "level": row["level"],
                "raw": row["distance_means_raw"],
                "norm": row["distance_means_normalized"],
                "ordered": row["ideally_ordered"],
                "order": row["ordering_statistics"],
                "purity_coarse": row["coarse_neighbor_purity_at_10"],
                "purity_fine": row["fine_neighbor_purity_at_10"],
            }
            for row in levels
        ]
    print(json.dumps({
        "out": str(OUT_DIR / "exp2_results.json"),
        "tangent_preservation": report["tangent_preservation"],
        "summary": summary,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
