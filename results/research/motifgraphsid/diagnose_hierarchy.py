#!/usr/bin/env python3
"""Independent validation-split multi-scale hierarchy diagnostic for v3/v6/v7 targets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
N_ITEMS = 9922
SAMPLE_SIZE = 2000
SCALES = (20, 80, 200)
SEED = 42


def hyperbolic_tangent_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    ln = np.linalg.norm(left, axis=1, keepdims=True)
    rn = np.linalg.norm(right, axis=1, keepdims=True)
    cosine = np.clip((left @ right.T) / np.maximum(ln * rn.T, 1e-12), -1.0, 1.0)
    one_minus = np.clip(1.0 - cosine, 0.0, 2.0)
    radial = np.sinh(0.5 * (ln - rn.T))
    angular = 0.5 * np.sinh(ln) * np.sinh(rn.T) * one_minus
    distance = 2.0 * np.arcsinh(np.sqrt(radial * radial + angular + 1e-14))
    np.fill_diagonal(distance, 0.0)
    return distance


def euclidean_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    sq = (left * left).sum(axis=1, keepdims=True) + (right * right).sum(axis=1)[None, :] - 2.0 * left @ right.T
    distance = np.sqrt(np.maximum(sq, 0.0))
    np.fill_diagonal(distance, 0.0)
    return distance


def main() -> None:
    valid = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/valid.parquet")
    rows: list[int] = []
    cols: list[int] = []
    for history, target in zip(valid["history"], valid["target"]):
        sequence = [int(item) for item in history] + [int(target)]
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left != right:
                rows.append(left)
                cols.append(right)
    transition = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(N_ITEMS, N_ITEMS)
    )
    transition.sum_duplicates()
    _ = transition.sum(axis=1).ravel()
    total_transitions = int(transition.nnz)
    undirected = (transition + transition.T).tocsr()
    support = np.asarray(undirected.sum(axis=1)).ravel()
    with np.load(HERE / "motifgraphsid_target_v3.npz", allow_pickle=False) as base:
        base_valid = np.asarray(base["valid"], dtype=np.uint8).astype(bool)
    active = np.where((support > 0) & base_valid)[0]
    rng = np.random.default_rng(SEED)
    if len(active) < SAMPLE_SIZE:
        raise RuntimeError("not enough active items for hierarchy diagnostic")
    sample = np.sort(rng.choice(active, size=SAMPLE_SIZE, replace=False))

    profile = transition[sample].toarray()
    profile_norm = np.linalg.norm(profile, axis=1, keepdims=True)
    keep = profile_norm[:, 0] > 0
    sample = sample[keep]
    profile = profile[keep] / profile_norm[keep]
    similarity = np.clip(profile @ profile.T, 0.0, 1.0)
    np.fill_diagonal(similarity, 1.0)
    reference_distance = 1.0 - similarity
    np.fill_diagonal(reference_distance, 0.0)
    condensed = squareform(reference_distance, checks=False)
    tree = linkage(condensed, method="average")
    labels = {
        scale: fcluster(tree, t=scale, criterion="maxclust") for scale in SCALES
    }
    nesting = {}
    for coarse, fine in zip(SCALES[:-1], SCALES[1:]):
        coarse_labels = labels[coarse]
        fine_labels = labels[fine]
        nested = True
        for fine_label in np.unique(fine_labels):
            members = coarse_labels[fine_labels == fine_label]
            if len(np.unique(members)) != 1:
                nested = False
                break
        nesting[f"{coarse}->{fine}"] = bool(nested)

    targets = {
        "v3_euclid": HERE / "motifgraphsid_target_v3.npz",
        "v6_hyperbolic": HERE / "motifgraphsid_target_v6_hyperbolic.npz",
        "v7_hyperbolic_canonical": HERE / "motifgraphsid_target_v7_hyperbolic.npz",
        "v8_hyperbolic_qc": HERE / "motifgraphsid_target_v8_hyperbolic.npz",
        "v9_hyperbolic_shell": HERE / "motifgraphsid_target_v9_hyperbolic.npz",
        "v10_hyperbolic_joint": HERE / "motifgraphsid_target_v10_hyperbolic.npz",
        "v11_hyperbolic_radial": HERE / "motifgraphsid_target_v11_hyperbolic.npz",
        "v12_hyperbolic_radial_canonical": HERE / "motifgraphsid_target_v12_hyperbolic.npz",
        "v13_hyperbolic_candidate_radial_canonical": HERE / "motifgraphsid_target_v13_hyperbolic.npz",
        "v14_hyperbolic_disentangled_canonical": HERE / "motifgraphsid_target_v14_hyperbolic.npz",
        "v15_hyperbolic_disentangled_natural": HERE / "motifgraphsid_target_v15_hyperbolic.npz",
        "v16_hyperbolic_additive_disentangled_natural": HERE / "motifgraphsid_target_v16_hyperbolic.npz",
        "v17_hyperbolic_additive_disentangled_canonical": HERE / "motifgraphsid_target_v17_hyperbolic.npz",
        "v18_hyperbolic_radial_base_additive": HERE / "motifgraphsid_target_v18_hyperbolic.npz",
        "v19_hyperbolic_decoupled_additive": HERE / "motifgraphsid_target_v19_hyperbolic.npz",
        "v20_hyperbolic_full_support_additive": HERE / "motifgraphsid_target_v20_hyperbolic.npz",
        "v21_hyperbolic_view_fusion": HERE / "motifgraphsid_target_v21_hyperbolic.npz",
        "v22_hyperbolic_view_fusion_radial": HERE / "motifgraphsid_target_v22_hyperbolic.npz",
        "v23_hyperbolic_view_fusion_self_ranked": HERE / "motifgraphsid_target_v23_hyperbolic.npz",
        "v24_hyperbolic_view_fusion_residual": HERE / "motifgraphsid_target_v24_hyperbolic.npz",
        "v25_hyperbolic_view_fusion_stopgrad_prototype": HERE / "motifgraphsid_target_v25_hyperbolic.npz",
        "v26_hyperbolic_view_fusion_dual_prototype": HERE / "motifgraphsid_target_v26_hyperbolic.npz",
        "v27_hyperbolic_view_fusion_dual_geometry": HERE / "motifgraphsid_target_v27_hyperbolic.npz",
        "v28_hyperbolic_view_fusion_dual_geometry_poe": HERE / "motifgraphsid_target_v28_hyperbolic.npz",
        "v29_hyperbolic_view_fusion_v3faithful_dual_geometry": HERE / "motifgraphsid_target_v29_hyperbolic.npz",
        "v30_hyperbolic_view_fusion_radial_prototype_dual_geometry": HERE / "motifgraphsid_target_v30_hyperbolic.npz",
        "v31_hyperbolic_view_fusion_tri_prototype_dual_geometry": HERE / "motifgraphsid_target_v31_hyperbolic.npz",
        "v32_hyperbolic_view_fusion_radial_modulated_fused_dual_geometry": HERE / "motifgraphsid_target_v32_hyperbolic.npz",
        "v33_hyperbolic_view_fusion_normalized_table_prototype_dual_geometry": HERE / "motifgraphsid_target_v33_hyperbolic.npz",
        "v34_hyperbolic_view_fusion_fused_aligned_dual_geometry": HERE / "motifgraphsid_target_v34_hyperbolic.npz",
        "v35_hyperbolic_view_fusion_cross_view_consistency_dual_geometry": HERE / "motifgraphsid_target_v35_hyperbolic.npz",
        "v36_hyperbolic_view_fusion_euclidean_cross_view_consistency_dual_geometry": HERE / "motifgraphsid_target_v36_hyperbolic.npz",
        "v37_hyperbolic_view_fusion_unit_view_normalized_dual_geometry": HERE / "motifgraphsid_target_v37_hyperbolic.npz",
        "v38_hyperbolic_view_fusion_reverse_consensus_consistency_dual_geometry": HERE / "motifgraphsid_target_v38_hyperbolic.npz",
    }
    loaded = {}
    for name, path in targets.items():
        with np.load(path, allow_pickle=False) as data:
            coords = np.asarray(data["coords"], dtype=np.float32)
            valid_mask = np.asarray(data["valid"], dtype=np.uint8).astype(bool)
        if not valid_mask[sample].all():
            raise RuntimeError(f"{name} target has invalid rows inside diagnostic sample")
        loaded[name] = coords[sample]

    reference_top10 = np.argsort(-similarity, axis=1)[:, 1:11]
    results = {}
    for name, coords in loaded.items():
        if name == "v3_euclid":
            distance = euclidean_distance(coords, coords)
        else:
            distance = hyperbolic_tangent_distance(coords, coords)
        working = distance.copy()
        np.fill_diagonal(working, np.inf)
        top10 = np.argsort(working, axis=1)[:, :10]
        overlap = np.mean([
            len(set(top10[i]) & set(reference_top10[i])) / 10.0 for i in range(len(coords))
        ])
        purity = {}
        for scale in SCALES:
            scale_labels = labels[scale]
            purity[str(scale)] = float(
                np.mean(scale_labels[top10] == scale_labels[:, None])
            )
        fine = labels[SCALES[-1]]
        medium = labels[SCALES[-2]]
        coarse = labels[SCALES[0]]
        upper_i, upper_j = np.triu_indices(len(coords), 1)
        same_fine = fine[upper_i] == fine[upper_j]
        same_coarse = coarse[upper_i] == coarse[upper_j]
        same_medium = medium[upper_i] == medium[upper_j]
        groups = {
            "same_fine": same_fine,
            "same_coarse_not_fine": same_coarse & ~same_fine,
            "same_medium_not_fine": same_medium & ~same_fine,
            "different_coarse": ~same_coarse,
        }
        medians = {
            key: float(np.median(distance[upper_i[mask], upper_j[mask]]))
            for key, mask in groups.items()
            if bool(mask.any())
        }
        results[name] = {
            "reference_neighbor_overlap_at_10": float(overlap),
            "knn_purity": purity,
            "pair_distance_medians": medians,
            "fine_over_different_coarse_ratio": float(
                medians["same_fine"] / max(medians["different_coarse"], 1e-12)
            ),
            "coarse_not_fine_over_different_coarse_ratio": float(
                medians["same_coarse_not_fine"] / max(medians["different_coarse"], 1e-12)
            ),
            "hierarchical_order_holds": bool(
                medians["same_fine"] < medians["same_coarse_not_fine"] < medians["different_coarse"]
            ),
        }
    output = {
        "schema": "genrec.motifgraphsid.hierarchy_diagnostic/1",
        "reference": {
            "source": "results/stage0_build_parquet_2018/valid.parquet",
            "uses_train_target_labels": False,
            "transition_edges": total_transitions,
            "sample_size": int(len(sample)),
            "seed": SEED,
            "clustering": "average linkage on cosine distance of row-normalized validation transition profiles",
            "scales": list(SCALES),
            "nested_partitions": nesting,
        },
        "targets_compared": {
            "v3_euclid": "Euclidean distance on v3 unit-norm fused motif coordinates",
            "v6_hyperbolic": "Lorentz hyperbolic distance on v6 unscaled tangent target",
            "v7_hyperbolic_canonical": "Lorentz hyperbolic distance on v7 mean-radius-canonical tangent target",
            "v8_hyperbolic_qc": "Lorentz hyperbolic distance on v8 query-candidate origin tangent target",
            "v9_hyperbolic_shell": "Lorentz hyperbolic distance on v9 unit-shell origin tangent target",
            "v10_hyperbolic_joint": "Lorentz hyperbolic distance on v10 joint motif-fusion origin tangent target",
            "v11_hyperbolic_radial": "Lorentz hyperbolic distance on v11 radial-only origin tangent target",
            "v12_hyperbolic_radial_canonical": "Lorentz hyperbolic distance on v12 canonical radial origin tangent target",
            "v13_hyperbolic_candidate_radial_canonical": "Lorentz hyperbolic distance on v13 query-fixed candidate-radial origin tangent target",
            "v14_hyperbolic_disentangled_canonical": "Lorentz hyperbolic distance on v14 disentangled radial+angular origin tangent target",
            "v15_hyperbolic_disentangled_natural": "Lorentz hyperbolic distance on v15 disentangled natural-scale origin tangent target",
            "v16_hyperbolic_additive_disentangled_natural": "Lorentz hyperbolic distance on v16 additive disentangled natural-scale origin tangent target",
            "v17_hyperbolic_additive_disentangled_canonical": "Lorentz hyperbolic distance on v17 additive disentangled canonical origin tangent target",
            "v18_hyperbolic_radial_base_additive": "Lorentz hyperbolic distance on v18 radial-base additive natural-scale origin tangent target",
            "v19_hyperbolic_decoupled_additive": "Lorentz hyperbolic distance on v19 decoupled additive z+r natural-scale origin tangent target",
            "v20_hyperbolic_full_support_additive": "Lorentz hyperbolic distance on v20 full-support radial-base additive natural-scale origin tangent target",
            "v21_hyperbolic_view_fusion": "Lorentz hyperbolic distance on v21 hyperbolic motif-view fusion unit-norm origin tangent target",
            "v22_hyperbolic_view_fusion_radial": "Lorentz hyperbolic distance on v22 radial-depth hyperbolic motif-view fusion natural-scale origin tangent target",
            "v23_hyperbolic_view_fusion_self_ranked": "Lorentz hyperbolic distance on v23 self-ranked hyperbolic motif-view fusion unit-norm origin tangent target",
            "v24_hyperbolic_view_fusion_residual": "Lorentz hyperbolic distance on v24 residual hyperbolic motif-view fusion natural-scale origin tangent target",
            "v25_hyperbolic_view_fusion_stopgrad_prototype": "Lorentz hyperbolic distance on v25 stop-gradient prototype hyperbolic motif-view fusion unit-norm origin tangent target",
            "v26_hyperbolic_view_fusion_dual_prototype": "Lorentz hyperbolic distance on v26 dual-prototype hyperbolic motif-view fusion unit-norm origin tangent target",
            "v27_hyperbolic_view_fusion_dual_geometry": "Lorentz hyperbolic distance on v27 dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v28_hyperbolic_view_fusion_dual_geometry_poe": "Lorentz hyperbolic distance on v28 PoE dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v29_hyperbolic_view_fusion_v3faithful_dual_geometry": "Lorentz hyperbolic distance on v29 v3-faithful dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v30_hyperbolic_view_fusion_radial_prototype_dual_geometry": "Lorentz hyperbolic distance on v30 radial-prototype dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v31_hyperbolic_view_fusion_tri_prototype_dual_geometry": "Lorentz hyperbolic distance on v31 tri-prototype dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v32_hyperbolic_view_fusion_radial_modulated_fused_dual_geometry": "Lorentz hyperbolic distance on v32 radial-modulated fused dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v33_hyperbolic_view_fusion_normalized_table_prototype_dual_geometry": "Lorentz hyperbolic distance on v33 normalized candidate-table prototype dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v34_hyperbolic_view_fusion_fused_aligned_dual_geometry": "Lorentz hyperbolic distance on v34 fused-aligned dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v35_hyperbolic_view_fusion_cross_view_consistency_dual_geometry": "Lorentz hyperbolic distance on v35 cross-view consistency dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v36_hyperbolic_view_fusion_euclidean_cross_view_consistency_dual_geometry": "Lorentz hyperbolic distance on v36 Euclidean cross-view consistency dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v37_hyperbolic_view_fusion_unit_view_normalized_dual_geometry": "Lorentz hyperbolic distance on v37 unit-view-normalized dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
            "v38_hyperbolic_view_fusion_reverse_consensus_consistency_dual_geometry": "Lorentz hyperbolic distance on v38 reverse consensus consistency dual-geometry hyperbolic motif-view fusion unit-norm origin tangent target",
        },
        "metrics": results,
    }
    out_path = HERE / "HIERARCHY_DIAGNOSTIC_v3_v6_v7_v8_v9_v10_v11_v12_v13_v14_v15_v16_v17_v18_v19_v20_v21_v22_v23_v24_v25_v26_v27_v28_v29_v30_v31_v32_v33_v34_v35_v36_v37_v38.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
