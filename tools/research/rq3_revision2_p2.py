#!/usr/bin/env python3
"""P2 geometry diagnostics for the decoupled radial RQ3 iteration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from tools.research.rq3_hyperbolic_geometry import expmap0
from tools.research.rq3_revision2_radial import R_MAX, R_MIN
from tools.research.rq3_revision_p2_geometry import (
    neighbor_overlap,
    relation_levels,
)
from tools.research.rq3_revision_geometry import curvature_distance

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results/research/rq3_revision2"
TARGET_DIR = OUT_DIR / "targets"
CLUSTER_PATH = REPO / "results/research/rq3_revision/p0_clusters.npz"
TAGS = ("R_E", "R_H", "R_E_rms", "R_H_rms")


def main():
    with np.load(CLUSTER_PATH, allow_pickle=False) as clusters:
        items = np.asarray(clusters["item_ids"], dtype=np.int64)
        labels = np.asarray(clusters["labels"], dtype=np.int32)
        thresholds = np.asarray(clusters["thresholds"], dtype=np.float64)
    pair_i, pair_j = np.triu_indices(len(items), k=1)
    results = {}
    for tag in TAGS:
        stats_path = TARGET_DIR / f"{tag}_stats.json"
        if not stats_path.is_file():
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        with np.load(REPO / stats["target_path"], allow_pickle=False) as data:
            coords_all = np.asarray(data["coords"], dtype=np.float64)
            valid_all = np.asarray(data["valid"], dtype=bool)
        if not valid_all[items].all():
            raise RuntimeError(f"{tag}: invalid reference item")
        coords = coords_all[items]
        geometry = stats["geometry"]
        curvature = float(stats["curvature"])
        if geometry == "euclidean":
            d_space = cdist(coords, coords, metric="euclidean")
        else:
            tangent_t = torch.from_numpy(coords).to(torch.float64)
            d_space = curvature_distance(
                tangent_t, tangent_t, curvature=curvature
            ).numpy()
            d_space = 0.5 * (d_space + d_space.T)
            np.fill_diagonal(d_space, 0.0)
        d_tangent = cdist(coords, coords, metric="euclidean")
        values = d_space[pair_i, pair_j]
        tangent_values = d_tangent[pair_i, pair_j]
        rng = np.random.default_rng(42 + 7)
        if values.size > 300000:
            sample = rng.choice(values.size, size=300000, replace=False)
        else:
            sample = np.arange(values.size)
        spearman = float(
            spearmanr(values[sample], tangent_values[sample]).statistic
        )
        space_geom = relation_levels(d_space, pair_i, pair_j, labels, thresholds)
        tangent_geom = (
            relation_levels(d_tangent, pair_i, pair_j, labels, thresholds)
            if geometry == "hyperbolic" else space_geom
        )
        preservation = {
            "spearman_space_vs_tangent_euclidean": spearman,
            "top10_neighbor_overlap_space_vs_tangent": (
                neighbor_overlap(d_space, d_tangent)
                if geometry == "hyperbolic" else 1.0
            ),
        }
        radial = {
            "norm_mean": float(np.linalg.norm(coords, axis=1).mean()),
            "norm_std": float(np.linalg.norm(coords, axis=1).std()),
            "norm_min": float(np.linalg.norm(coords, axis=1).min()),
            "norm_max": float(np.linalg.norm(coords, axis=1).max()),
            "fraction_within_5pct_of_bounds": float(stats["coordinates"][
                "fraction_within_5pct_of_bounds"
            ]),
            "radius_vs_train_support_spearman": float(
                stats["coordinates"]["radius_vs_train_support_spearman"]
            ),
            "radius_vs_train_popularity_spearman": float(
                stats["coordinates"]["radius_vs_train_popularity_spearman"]
            ),
        }
        results[tag] = {
            "tag": tag,
            "geometry": geometry,
            "radial_mode": stats.get("radial_mode", "bounded"),
            "radial_scale": stats.get("radial_scale"),
            "r_min": stats["r_min"],
            "r_max": stats["r_max"],
            "temperature": stats["temperature"],
            "fusion": stats["fusion"],
            "radial": radial,
            "effective_rank": stats["coordinates"]["effective_rank"],
            "geometry_metrics": space_geom,
            "tangent_geometry_metrics": tangent_geom,
            "tangent_preservation": preservation,
        }
        print(
            f"[p2-rev2] {tag} {geometry}/{stats.get('radial_mode','bounded')} "
            f"valR10={stats['fusion']['validation_top10']:.5f} "
            f"eff={stats['coordinates']['effective_rank']:.2f} "
            f"norm={radial['norm_mean']:.3f}±{radial['norm_std']:.3f} "
            f"bounds={radial['fraction_within_5pct_of_bounds']:.3f} "
            f"sup_spear={radial['radius_vs_train_support_spearman']:.3f} "
            f"L5_order={space_geom['levels'][-1]['ideally_ordered']} "
            f"L5_purity={space_geom['levels'][-1]['coarse_neighbor_purity_at_10']:.3f}/"
            f"{space_geom['levels'][-1]['fine_neighbor_purity_at_10']:.3f}",
            flush=True,
        )
    output = {
        "schema": "genrec.rq3rev2.p2_geometry/1",
        "dataset": "Amazon_2018_Instruments",
        "reference_items": int(len(items)),
        "results": results,
    }
    out_path = OUT_DIR / "p2_geometry_results.json"
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[p2-rev2] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
