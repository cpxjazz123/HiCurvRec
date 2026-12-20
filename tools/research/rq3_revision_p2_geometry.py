#!/usr/bin/env python3
"""Revised RQ3 P2: representation degeneration, validation ranking and geometry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from tools.research.rq3_hyperbolic_geometry import expmap0, logmap0
from tools.research.rq3_revision_geometry import curvature_distance

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results/research/rq3_revision"
TARGET_DIR = OUT_DIR / "targets"
CLUSTER_PATH = OUT_DIR / "p0_clusters.npz"
NEIGHBOR_K = 10
SAMPLE_PAIRS = 100000
SPEARMAN_SAMPLE = 300000
SEED = 42
CORE_TAGS = ("A", "B", "C", "D")
CURVATURE_TAGS = ("D_k025", "D_k05", "D_k2")
DIM_TAGS = ("A_dim16", "D_dim16", "A_dim64", "D_dim64")


def neighbor_purity(distance, labels, k=NEIGHBOR_K):
    work = distance.copy()
    np.fill_diagonal(work, np.inf)
    neighbors = np.argpartition(work, kth=k - 1, axis=1)[:, :k]
    return float((labels[neighbors] == labels[:, None]).mean())


def neighbor_overlap(da, db, k=NEIGHBOR_K):
    wa, wb = da.copy(), db.copy()
    np.fill_diagonal(wa, np.inf)
    np.fill_diagonal(wb, np.inf)
    na = np.argpartition(wa, kth=k - 1, axis=1)[:, :k]
    nb = np.argpartition(wb, kth=k - 1, axis=1)[:, :k]
    overlap = 0
    for a, b in zip(na, nb):
        overlap += len(set(a.tolist()) & set(b.tolist()))
    return float(overlap / (na.shape[0] * k))


def prob_less(left, right):
    if left.size == 0 or right.size == 0:
        return None
    sr = np.sort(right)
    counts = np.searchsorted(sr, left, side="right")
    return float((right.size - counts).sum() / (left.size * right.size))


def relation_levels(distance, pair_i, pair_j, labels, thresholds):
    values = distance[pair_i, pair_j].astype(np.float64)
    global_mean = float(values.mean())
    rng = np.random.default_rng(SEED)
    levels = []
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
        samples = {}
        stats = {}
        for name, mask in masks.items():
            inds = np.flatnonzero(mask)
            if inds.size == 0:
                stats[name] = {"n_pairs": 0, "mean_raw": None, "mean_normalized": None}
                samples[name] = np.zeros(0)
                continue
            vals = values[inds]
            stats[name] = {
                "n_pairs": int(inds.size),
                "mean_raw": float(vals.mean()),
                "mean_normalized": float(vals.mean() / global_mean),
                "std_raw": float(vals.std()),
            }
            if inds.size > SAMPLE_PAIRS:
                samp = rng.choice(inds, size=SAMPLE_PAIRS, replace=False)
                samples[name] = vals[np.isin(inds, samp)] if False else values[samp]
            else:
                samples[name] = vals
        fine_vals = samples["fine_same"]
        coarse_vals = samples["coarse_same_cross_fine"]
        inter_vals = samples["inter_coarse"]
        n_joint = min(fine_vals.size, coarse_vals.size, inter_vals.size, SAMPLE_PAIRS)
        joint = (
            float(np.mean(
                (fine_vals[:n_joint] < coarse_vals[:n_joint])
                & (coarse_vals[:n_joint] < inter_vals[:n_joint])
            ))
            if n_joint > 0 else None
        )
        fine_mean = stats["fine_same"]["mean_raw"]
        coarse_mean = stats["coarse_same_cross_fine"]["mean_raw"]
        inter_mean = stats["inter_coarse"]["mean_raw"]
        ordered = (
            bool(fine_mean < coarse_mean < inter_mean)
            if None not in (fine_mean, coarse_mean, inter_mean) else None
        )
        levels.append({
            "level": int(level),
            "coarse_threshold": float(thresholds[level - 1]),
            "fine_threshold": float(thresholds[level]),
            "distance_means_raw": {name: stats[name]["mean_raw"] for name in stats},
            "distance_means_normalized": {
                name: stats[name]["mean_normalized"] for name in stats
            },
            "pair_counts": {name: stats[name]["n_pairs"] for name in stats},
            "ideally_ordered": ordered,
            "order_probabilities": {
                "fine_lt_coarse": prob_less(fine_vals, coarse_vals),
                "coarse_lt_inter": prob_less(coarse_vals, inter_vals),
                "fine_lt_inter": prob_less(fine_vals, inter_vals),
                "joint_triple_order": joint,
            },
            "coarse_neighbor_purity_at_10": neighbor_purity(distance, coarse),
            "fine_neighbor_purity_at_10": neighbor_purity(distance, fine),
        })
    return {
        "global_pair_mean_distance": global_mean,
        "levels": levels,
    }


def main():
    with np.load(CLUSTER_PATH, allow_pickle=False) as clusters:
        items = np.asarray(clusters["item_ids"], dtype=np.int64)
        labels = np.asarray(clusters["labels"], dtype=np.int32)
        thresholds = np.asarray(clusters["thresholds"], dtype=np.float64)
    pair_i, pair_j = np.triu_indices(len(items), k=1)
    tags = list(CORE_TAGS) + [t for t in CURVATURE_TAGS + DIM_TAGS
                              if (TARGET_DIR / f"rq3rev_{t}_stats.json").is_file()]
    results = {}
    for tag in tags:
        stats_path = TARGET_DIR / f"rq3rev_{tag}_stats.json"
        if not stats_path.is_file():
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        target_path = REPO / stats["target_path"]
        with np.load(target_path, allow_pickle=False) as data:
            coords_all = np.asarray(data["coords"], dtype=np.float64)
            valid_all = np.asarray(data["valid"], dtype=bool)
        if not valid_all[items].all():
            raise RuntimeError(f"{tag}: some reference items invalid")
        coords = coords_all[items]
        norms = np.linalg.norm(coords, axis=1)
        space = stats["space"]
        curvature = float(stats["curvature"])
        if space == "euclidean":
            d_space = cdist(coords, coords, metric="euclidean")
            d_tangent = d_space
            hyper_constraint = None
            roundtrip = None
        else:
            tangent_t = torch.from_numpy(coords).to(torch.float64)
            d_space = curvature_distance(
                tangent_t, tangent_t, curvature=curvature
            ).numpy()
            d_space = 0.5 * (d_space + d_space.T)
            np.fill_diagonal(d_space, 0.0)
            d_tangent = cdist(coords, coords, metric="euclidean")
            point = expmap0(tangent_t)
            recovered = logmap0(point)
            roundtrip = float((recovered - tangent_t).abs().max().item())
            minkowski = -(point[:, 0] ** 2) + (point[:, 1:] ** 2).sum(dim=-1)
            hyper_constraint = float((minkowski + 1.0).abs().max().item())
        values = d_space[pair_i, pair_j]
        tangent_values = d_tangent[pair_i, pair_j]
        pair_quantiles = np.quantile(values, [0.0, 0.1, 0.5, 0.9, 1.0])
        tangent_quantiles = np.quantile(tangent_values, [0.0, 0.1, 0.5, 0.9, 1.0])
        rng = np.random.default_rng(SEED + 7)
        n_pairs = values.size
        sample = (rng.choice(n_pairs, size=SPEARMAN_SAMPLE, replace=False)
                  if n_pairs > SPEARMAN_SAMPLE else np.arange(n_pairs))
        spearman = float(
            spearmanr(values[sample], tangent_values[sample]).statistic
        )
        preservation = {
            "spearman_space_vs_tangent_euclidean": spearman,
            "top10_neighbor_overlap_space_vs_tangent": neighbor_overlap(
                d_space, d_tangent
            ) if space == "hyperbolic" else 1.0,
            "roundtrip_logmap_expmap_max_abs": roundtrip,
            "hyperboloid_constraint_max_abs": hyper_constraint,
            "space_pair_distance_quantiles_0_10_50_90_100": [
                float(x) for x in pair_quantiles
            ],
            "tangent_pair_distance_quantiles_0_10_50_90_100": [
                float(x) for x in tangent_quantiles
            ],
        }
        geometry = relation_levels(d_space, pair_i, pair_j, labels, thresholds)
        tangent_geometry = relation_levels(
            d_tangent, pair_i, pair_j, labels, thresholds
        ) if space == "hyperbolic" else geometry
        max_norm = float(stats["max_norm"])
        radial = {
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "norm_quantiles_0_10_50_90_100": [
                float(x) for x in np.quantile(norms, [0.0, 0.1, 0.5, 0.9, 1.0])
            ],
            "fraction_above_95pct_max_norm": float(
                np.mean(norms > 0.95 * max_norm)
            ),
            "fraction_at_unit_norm_within_1e-4": float(
                np.mean(np.abs(norms - 1.0) < 1e-4)
            ),
        }
        target_equivalence = None
        if tag == "A":
            v3 = np.load(
                REPO / "results/research/motifgraphsid/motifgraphsid_target_v3.npz",
                allow_pickle=False,
            )
            target_equivalence = {
                "v3_target_sha256": "5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3",
                "max_abs_coord_diff_vs_v3": float(
                    np.max(np.abs(coords_all - v3["coords"]))
                ),
                "valid_mask_equal_vs_v3": bool(
                    np.array_equal(valid_all, v3["valid"].astype(bool))
                ),
                "reported_digest": stats["content_digest"],
                "v3_content_digest": "7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1",
            }
        results[tag] = {
            "tag": tag,
            "group": stats["group"],
            "label": stats["label"],
            "space": space,
            "fuse_normalize": stats["fuse_normalize"],
            "curvature": curvature,
            "dim": int(stats["dim"]),
            "max_norm": max_norm,
            "temperature": stats["temperature"],
            "temperature_target_std": stats["temperature_target_std"],
            "unscaled_initial_logit_std": stats["unscaled_initial_logit_std"],
            "fusion": stats["fusion"],
            "coordinates": stats["coordinates"],
            "radial_distribution": radial,
            "pair_distance_quantiles_0_10_50_90_100": [
                float(x) for x in pair_quantiles
            ],
            "pair_distance_mean": float(values.mean()),
            "pair_distance_std": float(values.std()),
            "geometry": geometry,
            "tangent_geometry": tangent_geometry,
            "tangent_preservation": preservation,
            "target_equivalence": target_equivalence,
            "reference_items": int(len(items)),
        }
        print(
            f"[p2] {tag}: space={space} norm={stats['fuse_normalize']} "
            f"tau={stats['temperature']:.4f} valR@10={stats['fusion']['validation_top10']:.5f} "
            f"effrank={stats['coordinates']['effective_rank']:.2f} "
            f"norm_mean={radial['norm_mean']:.2f} norm_std={radial['norm_std']:.2f} "
            f"order0={geometry['levels'][0]['ideally_ordered']} "
            f"order5={geometry['levels'][-1]['ideally_ordered']}",
            flush=True,
        )
    output = {
        "schema": "genrec.rq3rev.p2_geometry/1",
        "dataset": "Amazon_2018_Instruments",
        "reference_items": int(len(items)),
        "reference_source": "P0 real support>=10 items",
        "core_groups": list(CORE_TAGS),
        "curvature_sweep_tags": list(CURVATURE_TAGS),
        "dimension_sweep_tags": list(DIM_TAGS),
        "results": results,
    }
    out_path = OUT_DIR / "p2_geometry_results.json"
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[p2] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
