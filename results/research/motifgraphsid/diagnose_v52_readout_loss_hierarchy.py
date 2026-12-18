#!/usr/bin/env python3
"""Reproducible v52 diagnostic: SID hierarchy, reference-edge survival and
partition survival of v50/v51 hyperbolic-readout candidates relative to v41.

The reference is built only from results/stage0_build_parquet_2018/valid.parquet.
No test labels and no training-fusion events are used for reference or evaluation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_v49_sid_reference_hierarchy as V49  # noqa: E402

V46 = V49.V46
SCALES = (5, 10, 20, 50, 100)
LEVELS = ("L1", "L2", "L3")
CANDIDATES = {
    "v3": {
        "arm": "TIGER_2018_motifgraphsid_v3_rq",
        "result": "STAGE3_RESULT_v3.json",
        "stats": "motifgraphsid_target_v3_stats.json",
    },
    "v38": {
        "arm": "TIGER_2018_motifgraphsid_v38_hyperbolic_rq",
        "result": "STAGE3_RESULT_v38_hyperbolic.json",
        "stats": "motifgraphsid_target_v38_hyperbolic_stats.json",
    },
    "v41": {
        "arm": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "result": "STAGE3_RESULT_v41_hyperbolic.json",
        "stats": "motifgraphsid_target_v41_hyperbolic_stats.json",
    },
    "v50": {
        "arm": "TIGER_2018_motifgraphsid_v50_hyperbolic_rq",
        "result": "STAGE3_RESULT_v50_hyperbolic.json",
        "stats": "motifgraphsid_target_v50_hyperbolic_stats.json",
    },
    "v51": {
        "arm": "TIGER_2018_motifgraphsid_v51_hyperbolic_rq",
        "result": "STAGE3_RESULT_v51_hyperbolic.json",
        "stats": "motifgraphsid_target_v51_hyperbolic_stats.json",
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_py(value):
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [to_py(v) for v in value.tolist()]
    return value


def partition_overlap(v41_labels: np.ndarray, candidate_labels: np.ndarray) -> dict:
    """Pairwise partition survival of candidate relative to v41."""
    a = np.asarray(v41_labels, dtype=np.int64)
    b = np.asarray(candidate_labels, dtype=np.int64)
    summary = V49.contingency_metrics(a, b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), dtype=np.float64)
    np.add.at(table, (ai, bi), 1.0)
    row = table.sum(axis=1)
    col = table.sum(axis=0)
    pairs_both = float((table * (table - 1.0) / 2.0).sum())
    pairs_a = float((row * (row - 1.0) / 2.0).sum())
    pairs_b = float((col * (col - 1.0) / 2.0).sum())
    return {
        "nmi": summary["nmi"],
        "ari": summary["ari"],
        "v41_same_prefix_pairs": pairs_a,
        "candidate_same_prefix_pairs": pairs_b,
        "shared_same_prefix_pairs": pairs_both,
        "v41_pair_survival_in_candidate": (
            float(pairs_both / pairs_a) if pairs_a > 0 else None
        ),
        "candidate_pair_precision_vs_v41": (
            float(pairs_both / pairs_b) if pairs_b > 0 else None
        ),
    }


def edge_survival(
    v41_labels: np.ndarray,
    candidate_labels: np.ndarray,
    ref_top: np.ndarray,
    scales=SCALES,
) -> dict:
    """Reference top-k directed edge capture survival of candidate vs v41."""
    n = int(v41_labels.size)
    out = {}
    for k in scales:
        kk = min(int(k), ref_top.shape[1])
        ref = ref_top[:, :kk]
        m41 = v41_labels[:, None] == v41_labels[ref]
        mc = candidate_labels[:, None] == candidate_labels[ref]
        e41 = int(m41.sum())
        ec = int(mc.sum())
        shared = int((m41 & mc).sum())
        out[str(k)] = {
            "v41_edge_capture": float(e41 / (n * kk)),
            "candidate_edge_capture": float(ec / (n * kk)),
            "delta_edge_capture_pp": float(100.0 * (ec - e41) / (n * kk)),
            "v41_captured_edges": e41,
            "candidate_captured_edges": ec,
            "shared_captured_edges": shared,
            "v41_edge_survival_in_candidate": (
                float(shared / e41) if e41 > 0 else None
            ),
            "candidate_new_edges_fraction": float(
                (mc & ~m41).sum() / (n * kk)
            ),
            "candidate_lost_v41_edges_fraction": float(
                (m41 & ~mc).sum() / (n * kk)
            ),
        }
    return out


def self_test() -> None:
    V49.self_test()
    a = np.array([0, 0, 1, 1], dtype=np.int64)
    b = np.array([0, 0, 0, 1], dtype=np.int64)
    overlap = partition_overlap(a, b)
    assert abs(overlap["v41_pair_survival_in_candidate"] - 0.5) < 1e-12
    assert abs(overlap["candidate_pair_precision_vs_v41"] - 1.0 / 3.0) < 1e-12
    assert abs(overlap["v41_same_prefix_pairs"] - 2.0) < 1e-12
    assert abs(overlap["candidate_same_prefix_pairs"] - 3.0) < 1e-12
    assert abs(overlap["shared_same_prefix_pairs"] - 1.0) < 1e-12
    ref_top = np.array([[1, 2], [0, 2], [0, 1], [0, 1]], dtype=np.int64)
    surv = edge_survival(a, b, ref_top, scales=(2,))
    assert abs(surv["2"]["v41_edge_capture"] - 0.25) < 1e-12
    assert abs(surv["2"]["candidate_edge_capture"] - 0.75) < 1e-12
    assert abs(surv["2"]["v41_edge_survival_in_candidate"] - 1.0) < 1e-12


def load_candidate(root: Path, key: str) -> dict:
    meta = CANDIDATES[key]
    result_path = HERE / meta["result"]
    result = json.loads(result_path.read_text())
    sid_path = Path(result["stage2_provenance"]["result_item_sids"])
    sid = json.loads(sid_path.read_text())
    stats = json.loads((HERE / meta["stats"]).read_text())
    target_path = Path(stats["target_path"])
    if not target_path.is_absolute():
        target_path = root / target_path
    valid = np.asarray(np.load(target_path, allow_pickle=True)["valid"], dtype=bool).reshape(-1)
    metrics_path = root / result["stage2_provenance"]["stage2_metrics_record"]
    stage2_metrics = json.loads(metrics_path.read_text())
    return {
        "arm": meta["arm"],
        "sid_path": sid_path,
        "sid_sha256": sha256_file(sid_path),
        "sid": sid,
        "result_path": result_path,
        "result": result,
        "target_path": target_path,
        "target_valid": valid,
        "stage2_metrics_path": metrics_path,
        "stage2_metrics": stage2_metrics,
        "stage3_metrics": result["stage3_run"]["metrics"],
        "stage3_layer_hits": result["stage3_run"].get("layer_hits", {}),
        "stage3_wall_time_s": result["stage3_run"].get("wall_time_s"),
    }


def main() -> None:
    root = V46.repo_root()
    self_test()
    reference = V49.build_reference(root)
    loaded = {key: load_candidate(root, key) for key in CANDIDATES}
    n_items = max(
        int(k) for c in loaded.values() for k in c["sid"]
    ) + 1
    all_valid = np.ones(n_items, dtype=bool)
    for cand in loaded.values():
        if cand["target_valid"].shape[0] != n_items:
            raise ValueError("target valid mask length mismatch")
        all_valid &= cand["target_valid"].astype(bool)
    normalized, ref_stats = V49.build_normalized_reference(
        root, n_items, reference["histories"], reference["next_targets"]
    )
    supported = np.asarray(normalized.getnnz(axis=1) > 0)
    common_indices = np.flatnonzero(supported & all_valid).astype(np.int64)
    n_common = int(common_indices.size)
    normalized_common = normalized[common_indices].tocsr()
    ref_top, _ = V46.sparse_topk_neighbors(normalized_common, V49.MAX_K)
    ref_partitions = {}
    ref_partition_stats = {}
    for k in SCALES:
        labels, stats = V49.reference_mutual_partition(ref_top, k)
        ref_partitions[str(k)] = labels
        ref_partition_stats[str(k)] = stats

    candidate_outputs = {}
    level_labels_all = {}
    summary = {}
    for key, cand in loaded.items():
        sid = cand["sid"]
        labels = {
            f"L{lvl}": V49.factorize_prefix_sid(common_indices, sid, lvl)
            for lvl in (1, 2, 3)
        }
        level_labels_all[key] = labels
        partition_stats = {
            lvl: V49.partition_counts(lbl) for lvl, lbl in labels.items()
        }
        captures = {
            lvl: V49.reference_edge_capture(lbl, ref_top, SCALES)
            for lvl, lbl in labels.items()
        }
        pair_frac = {lvl: partition_stats[lvl]["pair_fraction"] for lvl in LEVELS}
        enrichment = {}
        for lvl in LEVELS:
            enrichment[lvl] = {}
            for k in SCALES:
                kk = str(k)
                cap = captures[lvl][kk]["edge_capture"]
                pf = pair_frac[lvl]
                enrichment[lvl][kk] = {
                    "enrichment_ratio": float(cap / pf) if pf > 1e-15 else None,
                    "mode_excess_capture": float(cap - pf),
                }
        nested = V49.nested_edge_metrics(captures, pair_frac, SCALES)
        nmi_ari = {}
        for k in SCALES:
            kk = str(k)
            nmi_ari[kk] = {}
            for lvl in LEVELS:
                p = V49.contingency_metrics(labels[lvl], ref_partitions[kk])
                nmi_ari[kk][lvl] = {"nmi": p["nmi"], "ari": p["ari"]}
        mode_geom = V49.reference_mode_geometry(normalized_common, labels)
        layer_hits = dict(cand["stage3_layer_hits"])
        n_eval = int(cand["result"]["stage3_run"]["n_eval"])
        layer_ratios = {
            "L2_given_L1": layer_hits.get("L2_given_L1"),
            "L3_given_L2": layer_hits.get("L3_given_L2"),
            "full_over_L3": (
                float(layer_hits.get("full", 0) / layer_hits.get("L3", 1))
                if layer_hits.get("L3")
                else None
            ),
            "L1_first_loss_fraction": (
                float(layer_hits.get("L1_first_loss", 0) / n_eval)
                if layer_hits.get("L1_first_loss") is not None else None
            ),
            "L2_first_loss_fraction": (
                float(layer_hits.get("L2_first_loss", 0) / n_eval)
                if layer_hits.get("L2_first_loss") is not None else None
            ),
            "L3_first_loss_fraction": (
                float(layer_hits.get("L3_first_loss", 0) / n_eval)
                if layer_hits.get("L3_first_loss") is not None else None
            ),
        }
        stage2_fields = {
            "l1_collision": cand["stage2_metrics"]["l1_collision"],
            "l2_collision": cand["stage2_metrics"]["l2_collision"],
            "l3_collision": cand["stage2_metrics"]["l3_collision"],
            "l1_distinct": cand["stage2_metrics"]["l1_distinct"],
            "distinct_l2_prefixes": cand["stage2_metrics"]["distinct_l2_prefixes"],
            "distinct_l3_triples": cand["stage2_metrics"]["distinct_l3_triples"],
            "l3_refinement_gain_bits": cand["stage2_metrics"]["l3_refinement_gain_bits"],
            "l1_hard_er": cand["stage2_metrics"]["l1_hard_er"],
            "l1_positive_hit_rate": cand["stage2_metrics"]["l1_positive_hit_rate"],
            "l1_negative_hit_probability": cand["stage2_metrics"]["l1_negative_hit_probability"],
            "codebook_occupancy": cand["stage2_metrics"]["codebook_occupancy"],
            "max_bucket_by_level": cand["stage2_metrics"]["max_bucket_by_level"],
            "audit_loss": cand["stage2_metrics"]["stage2_dynamics"]["audit_loss"],
            "audit_swap_delta": cand["stage2_metrics"]["stage2_dynamics"]["audit_swap_delta"],
        }
        candidate_outputs[key] = {
            "arm": cand["arm"],
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": cand["sid_sha256"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": sha256_file(cand["result_path"]),
            "target_path": str(cand["target_path"].relative_to(root))
            if cand["target_path"].is_relative_to(root) else str(cand["target_path"]),
            "partition_stats": partition_stats,
            "reference_edge_capture": captures,
            "reference_enrichment": enrichment,
            "nested_refinement": nested,
            "nmi_ari_vs_reference_mutual_components": nmi_ari,
            "reference_mode_separation": mode_geom,
            "stage2": stage2_fields,
            "stage3": {
                "metrics": cand["stage3_metrics"],
                "layer_hits": layer_hits,
                "layer_hit_ratios": layer_ratios,
                "wall_time_s": cand["stage3_wall_time_s"],
            },
        }
        row = {
            "L1_groups": partition_stats["L1"]["n_groups"],
            "L2_groups": partition_stats["L2"]["n_groups"],
            "L3_groups": partition_stats["L3"]["n_groups"],
            "L1_pair_fraction": partition_stats["L1"]["pair_fraction"],
            "L2_pair_fraction": partition_stats["L2"]["pair_fraction"],
            "L3_pair_fraction": partition_stats["L3"]["pair_fraction"],
            "L1_edge_capture@10": captures["L1"]["10"]["edge_capture"],
            "L2_edge_capture@10": captures["L2"]["10"]["edge_capture"],
            "L3_edge_capture@10": captures["L3"]["10"]["edge_capture"],
            "L1_edge_capture@100": captures["L1"]["100"]["edge_capture"],
            "L2_edge_capture@100": captures["L2"]["100"]["edge_capture"],
            "L3_edge_capture@100": captures["L3"]["100"]["edge_capture"],
            "L1_enrichment@10": enrichment["L1"]["10"]["enrichment_ratio"],
            "L2_enrichment@10": enrichment["L2"]["10"]["enrichment_ratio"],
            "L3_enrichment@10": enrichment["L3"]["10"]["enrichment_ratio"],
            "L1_enrichment@100": enrichment["L1"]["100"]["enrichment_ratio"],
            "L2_enrichment@100": enrichment["L2"]["100"]["enrichment_ratio"],
            "L3_enrichment@100": enrichment["L3"]["100"]["enrichment_ratio"],
            "L1_to_L2_lift@10": nested["10"]["L1_to_L2"]["lift"],
            "L2_to_L3_lift@10": nested["10"]["L2_to_L3"]["lift"],
            "L1_to_L2_lift@100": nested["100"]["L1_to_L2"]["lift"],
            "L2_to_L3_lift@100": nested["100"]["L2_to_L3"]["lift"],
            "L1_mode_gap": mode_geom["separation"]["L1_within_minus_across_L1"],
            "L2_mode_gap": mode_geom["separation"]["L2_within_minus_siblings"],
            "L3_mode_gap": mode_geom["separation"]["L3_within_minus_siblings"],
            "stage2_l3_collision": stage2_fields["l3_collision"],
            "stage2_l1_positive_hit_rate": stage2_fields["l1_positive_hit_rate"],
            "stage3_R@5": cand["stage3_metrics"].get("test_R@5"),
            "stage3_R@10": cand["stage3_metrics"].get("test_R@10"),
            "stage3_NDCG@5": cand["stage3_metrics"].get("test_NDCG@5"),
            "stage3_NDCG@10": cand["stage3_metrics"].get("test_NDCG@10"),
            "stage3_L1_hits": layer_hits.get("L1"),
            "stage3_L2_hits": layer_hits.get("L2"),
            "stage3_L3_hits": layer_hits.get("L3"),
            "stage3_full_hits": layer_hits.get("full"),
        }
        summary[key] = row

    # Readout-loss candidates vs parity target v41 (same target geometry).
    survival_vs_v41 = {}
    v41_labels = level_labels_all["v41"]
    for key in CANDIDATES:
        if key == "v41":
            continue
        labels = level_labels_all[key]
        survival_vs_v41[key] = {}
        for lvl in LEVELS:
            base_stats = candidate_outputs["v41"]
            cand_stats = candidate_outputs[key]
            survival_vs_v41[key][lvl] = {
                "partition_overlap": partition_overlap(v41_labels[lvl], labels[lvl]),
                "reference_edge_survival": edge_survival(
                    v41_labels[lvl], labels[lvl], ref_top, SCALES
                ),
                "edge_capture_delta_pp_by_k": {
                    str(k): float(
                        100.0 * (
                            cand_stats["reference_edge_capture"][lvl][str(k)]["edge_capture"]
                            - base_stats["reference_edge_capture"][lvl][str(k)]["edge_capture"]
                        )
                    )
                    for k in SCALES
                },
                "enrichment_delta_by_k": {
                    str(k): float(
                        (cand_stats["reference_enrichment"][lvl][str(k)]["enrichment_ratio"] or 0.0)
                        - (base_stats["reference_enrichment"][lvl][str(k)]["enrichment_ratio"] or 0.0)
                    )
                    for k in SCALES
                },
                "mode_gap_delta": float(
                    (cand_stats["reference_mode_separation"]["separation"][
                        {"L1": "L1_within_minus_across_L1",
                         "L2": "L2_within_minus_siblings",
                         "L3": "L3_within_minus_siblings"}[lvl]
                    ] or 0.0)
                    - (base_stats["reference_mode_separation"]["separation"][
                        {"L1": "L1_within_minus_across_L1",
                         "L2": "L2_within_minus_siblings",
                         "L3": "L3_within_minus_siblings"}[lvl]
                    ] or 0.0)
                ),
            }

    # Focused readout-loss summary for v50/v51 relative to v41.
    readout_focus = {}
    for key in ("v50", "v51"):
        s = survival_vs_v41[key]
        readout_focus[key] = {
            "stage3_minus_v41": {
                name: float(summary[key][name] - summary["v41"][name])
                for name in ("stage3_R@5", "stage3_R@10", "stage3_NDCG@5", "stage3_NDCG@10")
            },
            "L1_pair_survival_in_candidate": {
                lvl: s[lvl]["partition_overlap"]["v41_pair_survival_in_candidate"]
                for lvl in LEVELS
            },
            "candidate_L1_pair_precision_vs_v41": {
                lvl: s[lvl]["partition_overlap"]["candidate_pair_precision_vs_v41"]
                for lvl in LEVELS
            },
            "v41_L1_edge_survival@10": {
                lvl: s[lvl]["reference_edge_survival"]["10"]["v41_edge_survival_in_candidate"]
                for lvl in LEVELS
            },
            "v41_L1_edge_survival@100": {
                lvl: s[lvl]["reference_edge_survival"]["100"]["v41_edge_survival_in_candidate"]
                for lvl in LEVELS
            },
            "L1_edge_capture_delta_pp@10": {
                lvl: s[lvl]["edge_capture_delta_pp_by_k"]["10"] for lvl in LEVELS
            },
            "L1_mode_gap_delta": {lvl: s[lvl]["mode_gap_delta"] for lvl in LEVELS},
        }

    output = {
        "schema": "genrec.motifgraphsid.v52_diagnostic_readout_loss_hierarchy/1",
        "scope": "diagnostic-only (no formal Stage2/Stage3 training)",
        "candidates": list(CANDIDATES),
        "independence_and_leakage_boundary": {
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "valid_parquet_sha256": sha256_file(reference["valid_path"]),
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "validation_rows": int(reference["valid_rows"]),
            **ref_stats,
            "common_valid_supported_items": n_common,
        },
        "reference_mutual_component_partitions": ref_partition_stats,
        "candidate_summary": summary,
        "candidates_detail": candidate_outputs,
        "survival_vs_v41": survival_vs_v41,
        "readout_loss_focus_v50_v51": readout_focus,
        "definitions": {
            "partition_pair_survival": "Fraction of unordered pairs sharing a v41 SID prefix level l that also share candidate prefix level l (computed from exact contingency table on 9885 common items).",
            "candidate_pair_precision": "Fraction of candidate same-prefix pairs at level l that were also same-prefix in v41.",
            "reference_edge_survival": "For directed reference top-k edges captured by v41 at SID level l, fraction also captured by candidate at level l.",
            "edge_capture_delta_pp": "100 * (candidate edge_capture - v41 edge_capture) at scale k.",
            "reference_mode_separation": "Exact reference-cosine means; L1 within vs across-L1, L2 within vs same-L1 sibling, L3 within vs same-L2 sibling.",
            "stage3_layer_hit_ratios": "Derived from Stage3 count-only layer_hits: L2_given_L1, L3_given_L2, full_over_L3, and L1/L2/L3_first_loss fractions over n_eval=24772.",
        },
    }
    out_path = HERE / "V52_DIAGNOSTIC_READOUT_LOSS_HIERARCHY.json"
    out_path.write_text(
        json.dumps(to_py(output), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(out_path.relative_to(root)), "n_common": n_common}, indent=2))
    for key in CANDIDATES:
        r = summary[key]
        print(
            key,
            "L1/L2/L3 edge@10",
            f"{r['L1_edge_capture@10']:.4f}/{r['L2_edge_capture@10']:.4f}/{r['L3_edge_capture@10']:.4f}",
            "enrich@10",
            f"{r['L1_enrichment@10']:.3f}/{r['L2_enrichment@10']:.3f}/{r['L3_enrichment@10']:.3f}",
            "mode_gap",
            f"{r['L1_mode_gap']:.5f}/{r['L2_mode_gap']:.5f}/{r['L3_mode_gap']:.5f}",
            "L3coll",
            f"{r['stage2_l3_collision']:.5f}",
            "R10",
            f"{r['stage3_R@10']:.5f}",
            "NDCG10",
            f"{r['stage3_NDCG@10']:.5f}",
        )
    for key, focus in readout_focus.items():
        print(key, "vs v41 focus", json.dumps(focus, indent=2))


if __name__ == "__main__":
    main()
