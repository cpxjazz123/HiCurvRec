#!/usr/bin/env python3
"""v80 diagnostic: MotifGraphSID next-item-ranking-only hyperbolic scope audit.

Diagnostic-only. Reads saved result JSONs, Stage2 metrics records, SIDs, export
manifests, frozen target files (for sha256 only), and existing Stage4 collect
bundles. Does not read train/valid/test parquet labels and launches no training.

Round 83 was skipped by the operator; after the prompt was narrowed so that
hyperbolic geometry is allowed only in next-item ranking, this script classifies
all saved MotifGraphSID arms by where hyperbolic geometry enters, verifies
catalogue-only SID/Stage3 consistency, and summarizes in-scope ranking evidence.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RESULT_DIR = REPO / "results" / "research" / "motifgraphsid"
OUT_JSON = RESULT_DIR / "V80_NEXT_ITEM_RANKING_SCOPE_AUDIT.json"

BASELINE_VERSIONS = {"v3", "v4", "v5"}
READOUT_HYPERBOLIC_VERSIONS = {
    "v50_hyperbolic",
    "v51_hyperbolic",
    "v53_hyperbolic",
    "v54_hyperbolic",
    "v55_hyperbolic",
    "v57_hyperbolic",
    "v59_hyperbolic",
    "v60_hyperbolic",
    "v62_hyperbolic",
    "v64_hyperbolic",
    "v66_hyperbolic",
    "v68_hyperbolic",
}
QUANTIZATION_HYPERBOLIC_VERSIONS = {"v75_hyperbolic"}
TARGET_TRANSFORM_HYPERBOLIC_VERSIONS = {"v72_hyperbolic", "v74_hyperbolic"}

CATEGORY_DESCRIPTIONS = {
    "baseline_euclidean": (
        "Euclidean baseline/rejected target-scale or candidate-prior arms; "
        "no hyperbolic ranking/readout mechanism."
    ),
    "ranking_only": (
        "Hyperbolic geometry enters only motif-fusion next-item ranking/teacher "
        "training; exported coordinates are raw fused network outputs, RQ-VAE "
        "structure readout is pure Huber, quantization and Sinkhorn rules are unchanged."
    ),
    "readout_hyperbolic": (
        "Mechanism adds a hyperbolic/Lorentz term to RQ-VAE readout supervision "
        "(out of scope under next-item-ranking-only prompt)."
    ),
    "quantization_hyperbolic": (
        "Mechanism swaps RQ-VAE codebook quantization cost to hyperbolic distance "
        "(out of scope under next-item-ranking-only prompt)."
    ),
    "target_transform_hyperbolic": (
        "Mechanism builds the exported RQ-VAE target through a post-hoc hyperbolic/"
        "tangent-isometry transform rather than ranking-only training (out of scope)."
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_recorded(path_value: Any) -> Path | None:
    if not path_value:
        return None
    p = Path(str(path_value))
    if p.exists():
        return p
    marker = "GeneRec/"
    s = str(p)
    if marker in s:
        rel = s.split(marker, 1)[1]
        candidate = REPO / rel
        if candidate.exists():
            return candidate
    return p


def normalize_version(result_path: Path) -> str:
    stem = result_path.name
    if stem.startswith("STAGE3_RESULT_"):
        stem = stem[len("STAGE3_RESULT_"):]
    if stem.endswith(".json"):
        stem = stem[:-len(".json")]
    return stem


def category_for_version(version: str) -> str:
    if version in BASELINE_VERSIONS:
        return "baseline_euclidean"
    if version in READOUT_HYPERBOLIC_VERSIONS:
        return "readout_hyperbolic"
    if version in QUANTIZATION_HYPERBOLIC_VERSIONS:
        return "quantization_hyperbolic"
    if version in TARGET_TRANSFORM_HYPERBOLIC_VERSIONS:
        return "target_transform_hyperbolic"
    if version.startswith("v") and version[1:].split("_", 1)[0].isdigit():
        return "ranking_only"
    return "unclassified"


def prefix_counts(rows: np.ndarray, level: int) -> np.ndarray:
    _, counts = np.unique(rows[:, :level], axis=0, return_counts=True)
    return counts


def prefix_entropy_bits(rows: np.ndarray, level: int) -> float:
    counts = prefix_counts(rows, level).astype(np.float64)
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


def catalogue_metrics(rows: np.ndarray) -> dict[str, Any]:
    n = int(rows.shape[0])
    distinct_l1 = int(np.unique(rows[:, :1], axis=0).shape[0])
    distinct_l2 = int(np.unique(rows[:, :2], axis=0).shape[0])
    distinct_l3 = int(np.unique(rows[:, :3], axis=0).shape[0])
    distinct_full = int(np.unique(rows, axis=0).shape[0])
    h1 = prefix_entropy_bits(rows, 1)
    h2 = prefix_entropy_bits(rows, 2)
    h3 = prefix_entropy_bits(rows, 3)
    prefix_max_bucket = [int(prefix_counts(rows, k).max()) for k in (1, 2, 3)]
    symbol_max_frequency = [
        int(np.unique(rows[:, i], return_counts=True)[1].max()) for i in range(3)
    ]
    return {
        "items": n,
        "columns": int(rows.shape[1]),
        "l1_distinct": distinct_l1,
        "distinct_l2_prefixes": distinct_l2,
        "distinct_l3_triples": distinct_l3,
        "distinct_full": distinct_full,
        "l1_collision": 1.0 - distinct_l1 / n,
        "l2_collision": 1.0 - distinct_l2 / n,
        "l3_collision": 1.0 - distinct_l3 / n,
        "l4_collision": 1.0 - distinct_full / n,
        "entropy_bits": {"L1": h1, "L2": h2, "L3": h3},
        "conditional_g3_bits": h3 - h2,
        "l3_refinement_gain_bits": h3 - h2,
        "prefix_max_bucket_by_level": prefix_max_bucket,
        "codebook_symbol_max_frequency_by_level": symbol_max_frequency,
        "codebook_column_occupancy": [int(len(np.unique(rows[:, i]))) for i in range(rows.shape[1])],
    }


def float_equal(a: Any, b: Any, tol: float = 1e-8) -> bool:
    try:
        return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def compare_metrics(mismatches: list[dict[str, Any]], prefix: str, expected: Any, actual: Any,
                    tol: float = 1e-8) -> None:
    if expected is None:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k, v in expected.items():
            if k in actual:
                compare_metrics(mismatches, f"{prefix}.{k}", v, actual[k], tol)
        return
    if isinstance(expected, (int, np.integer)) and not isinstance(expected, bool):
        if int(expected) != int(actual):
            mismatches.append({"field": prefix, "recorded": expected, "recomputed": actual})
        return
    if isinstance(expected, float) or isinstance(actual, float):
        if not float_equal(expected, actual, tol):
            mismatches.append({"field": prefix, "recorded": expected, "recomputed": actual})
        return
    if expected != actual:
        mismatches.append({"field": prefix, "recorded": expected, "recomputed": actual})


def extract_builder_stats(result_obj: dict[str, Any]) -> dict[str, Any] | None:
    sp = result_obj.get("stage2_provenance") or {}
    target = sp.get("target") or {}
    candidates: list[dict[str, Any]] = []
    if isinstance(target.get("fusion"), dict):
        candidates.append(target["fusion"])
    md = result_obj.get("mechanism_diagnosis")
    if isinstance(md, dict):
        for _, value in md.items():
            if isinstance(value, dict):
                candidates.append(value)
    want_keys = (
        "initial_loss", "final_loss", "training_top1", "training_top5", "training_top10",
        "outer_validation_top1", "outer_validation_top5", "outer_validation_top10",
        "outer_validation_top10_diagnostic", "effective_rank",
    )
    for cand in candidates:
        if any(k in cand for k in want_keys):
            out: dict[str, Any] = {}
            for k in (
                "epochs", "batch_size", "initial_loss", "final_loss",
                "training_top1", "training_top5", "training_top10",
                "outer_validation_top1", "outer_validation_top5",
                "outer_validation_top10_diagnostic", "outer_validation_top10",
                "effective_rank", "stop_gradient_prototypes",
                "reverse_consensus_consistency_teacher_aggregation",
            ):
                if k in cand:
                    out[k] = cand[k]
            if "outer_validation_top10" not in out and "outer_validation_top10_diagnostic" in out:
                out["outer_validation_top10"] = out["outer_validation_top10_diagnostic"]
            elif "outer_validation_top10_diagnostic" not in out and "outer_validation_top10" in out:
                out["outer_validation_top10_diagnostic"] = out["outer_validation_top10"]
            return out
    return None


def stage4_summary(bundle_path: Path) -> dict[str, Any]:
    d = json.loads(bundle_path.read_text(encoding="utf-8"))
    vp = d.get("validation_paired") or {}
    levels_in = vp.get("levels") or {}
    levels: dict[str, Any] = {}
    for name, item in levels_in.items():
        levels[name] = {
            "n": item.get("n"),
            "candidate_hits": item.get("candidate_hits"),
            "baseline_hits": item.get("baseline_hits"),
            "candidate_rate": item.get("candidate_rate"),
            "baseline_rate": item.get("baseline_rate"),
            "delta_pp": item.get("delta_pp"),
            "mcnemar_p": item.get("mcnemar_p"),
            "bootstrap_ci95_pp": item.get("bootstrap_ci95_pp"),
            "discordant": item.get("discordant"),
        }
    sl = d.get("sid_layers") or {}
    tg = d.get("target_geometry") or {}
    return {
        "bundle_path": str(bundle_path.relative_to(REPO)),
        "bundle_sha256": sha256_file(bundle_path),
        "arm": d.get("arm"),
        "baseline": d.get("baseline"),
        "validation_paired": {"ks": vp.get("ks"), "levels": levels},
        "sid_layers": {
            "candidate_global": sl.get("candidate_global"),
            "baseline_global": sl.get("baseline_global"),
            "bucket_migration": sl.get("bucket_migration"),
        },
        "target_geometry": {
            "neighbor_overlap_at_10_vs_baseline": tg.get("neighbor_overlap_at_10_vs_baseline"),
            "valid_mask_agreement": tg.get("valid_mask_agreement"),
            "candidate_geometry": tg.get("candidate_geometry"),
            "baseline_geometry": tg.get("baseline_geometry"),
        },
    }


def spearman_report(xs: list[float], ys: list[float]) -> dict[str, Any] | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    try:
        from scipy.stats import spearmanr  # type: ignore
    except Exception:
        return None
    res = spearmanr(xs, ys)
    return {"n": len(xs), "spearman_rho": float(res.statistic), "p": float(res.pvalue)}


def main() -> int:
    files = sorted(RESULT_DIR.glob("STAGE3_RESULT_*.json"))
    records: dict[str, Any] = {}
    legacy_skipped: list[dict[str, Any]] = []
    integrity_issues: list[dict[str, Any]] = []
    secondary_metric_anomalies: list[dict[str, Any]] = []
    metric_definition_notes: dict[str, Any] = {
        "max_bucket_definition_counts": {},
        "max_bucket_definition_versions": {},
    }
    export_anomalies: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}

    for result_path in files:
        version = normalize_version(result_path)
        result_obj = json.loads(result_path.read_text(encoding="utf-8"))
        sp = result_obj.get("stage2_provenance")
        if not isinstance(sp, dict) or not sp.get("run_id") or not sp.get("result_item_sids"):
            legacy_skipped.append({
                "file": str(result_path.relative_to(REPO)),
                "version": version,
                "arm": result_obj.get("arm"),
                "reason": "no stage2_provenance/run_id/result_item_sids",
            })
            continue

        category = category_for_version(version)
        category_counts[category] = category_counts.get(category, 0) + 1
        arm = result_obj.get("arm")
        sr = result_obj.get("stage3_run") or {}
        metrics = sr.get("metrics") or {}
        layer_hits = sr.get("layer_hits") or {}
        n_eval = sr.get("n_eval")
        arm_issues: list[dict[str, Any]] = []

        # SID hash + catalogue metrics (first three codes; no parquet labels).
        sid_path = resolve_recorded(sp.get("result_item_sids"))
        sid_exists = bool(sid_path and sid_path.exists())
        sid_sha_actual = sha256_file(sid_path) if sid_exists else None
        sid_sha_expected = sp.get("sid_sha256")
        sid_sha_match = bool(sid_exists and sid_sha_actual == sid_sha_expected)
        if not sid_sha_match:
            arm_issues.append({"field": "sid_sha256", "recorded": sid_sha_expected, "actual": sid_sha_actual})

        computed_metrics: dict[str, Any] | None = None
        metric_record_mismatches: list[dict[str, Any]] = []
        arm_secondary_metric_anomalies: list[dict[str, Any]] = []
        max_bucket_definition: str | None = None
        if sid_exists:
            sid_payload = json.loads(sid_path.read_text(encoding="utf-8"))
            sorted_keys = sorted(sid_payload, key=lambda x: int(x))
            rows = np.asarray([sid_payload[k] for k in sorted_keys], dtype=np.int64)
            computed_metrics = catalogue_metrics(rows)

            # Compare Stage3 result provenance fields.
            prov_mismatches: list[dict[str, Any]] = []
            compare_metrics(prov_mismatches, "sp.l1_distinct", sp.get("l1_distinct"), computed_metrics["l1_distinct"], 0)
            compare_metrics(prov_mismatches, "sp.distinct_l2_prefixes", sp.get("distinct_l2_prefixes"), computed_metrics["distinct_l2_prefixes"], 0)
            compare_metrics(prov_mismatches, "sp.distinct_l3_triples", sp.get("distinct_l3_triples"), computed_metrics["distinct_l3_triples"], 0)
            for k in ("l1_collision", "l2_collision", "l3_collision"):
                compare_metrics(prov_mismatches, f"sp.{k}", sp.get(k), computed_metrics[k], 1e-8)
            metric_record_mismatches.extend(prov_mismatches)

            # Compare persisted Stage2 metrics record when present.
            rec_path = resolve_recorded(sp.get("stage2_metrics_record"))
            if rec_path and rec_path.exists():
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                for k in (
                    "l1_collision", "l2_collision", "l3_collision", "l4_collision",
                    "l1_distinct", "distinct_l2_prefixes", "distinct_l3_triples",
                    "conditional_g3_bits", "l3_refinement_gain_bits",
                ):
                    compare_metrics(metric_record_mismatches, f"metric.{k}", rec.get(k), computed_metrics.get(k), 1e-8)
                # distinct_full had a historical field-label quirk in some arms:
                # recorded distinct_full equals 3-level distinct even though the
                # saved SID has 9922 unique 4-code rows and l4_collision is 0.0.
                rec_distinct_full = rec.get("distinct_full")
                if rec_distinct_full is not None and int(rec_distinct_full) != computed_metrics["distinct_full"]:
                    anomaly = {
                        "field": "metric.distinct_full",
                        "recorded": rec_distinct_full,
                        "recomputed_four_code_distinct": computed_metrics["distinct_full"],
                        "recomputed_l3_distinct": computed_metrics["distinct_l3_triples"],
                        "recorded_l4_collision": rec.get("l4_collision"),
                    }
                    if (int(rec_distinct_full) == computed_metrics["distinct_l3_triples"]
                            and rec.get("l4_collision") == 0.0):
                        arm_secondary_metric_anomalies.append(anomaly)
                    else:
                        metric_record_mismatches.append(anomaly)
                compare_metrics(metric_record_mismatches, "metric.entropy_bits", rec.get("entropy_bits"), computed_metrics["entropy_bits"], 1e-8)
                rec_max_bucket = rec.get("max_bucket_by_level")
                if isinstance(rec_max_bucket, list) and len(rec_max_bucket) == 3:
                    if rec_max_bucket == computed_metrics["prefix_max_bucket_by_level"]:
                        max_bucket_definition = "prefix"
                    elif rec_max_bucket == computed_metrics["codebook_symbol_max_frequency_by_level"]:
                        max_bucket_definition = "codebook_symbol"
                    else:
                        metric_record_mismatches.append({
                            "field": "metric.max_bucket_by_level",
                            "recorded": rec_max_bucket,
                            "recomputed_prefix": computed_metrics["prefix_max_bucket_by_level"],
                            "recomputed_symbol": computed_metrics["codebook_symbol_max_frequency_by_level"],
                        })
                    if max_bucket_definition:
                        metric_definition_notes["max_bucket_definition_counts"][max_bucket_definition] = (
                            metric_definition_notes["max_bucket_definition_counts"].get(max_bucket_definition, 0) + 1
                        )
                        metric_definition_notes["max_bucket_definition_versions"].setdefault(max_bucket_definition, []).append(version)
                if rec.get("sid_sha256") != sid_sha_actual:
                    metric_record_mismatches.append({
                        "field": "metric.sid_sha256",
                        "recorded": rec.get("sid_sha256"),
                        "recomputed": sid_sha_actual,
                    })
            else:
                arm_issues.append({"field": "stage2_metrics_record", "error": "missing file"})

        # Manifest flags.
        manifest_info: dict[str, Any] = {"exists": False}
        if sid_exists:
            man_path = sid_path.parent / "export_manifest.json"
            manifest_info["exists"] = man_path.exists()
            if man_path.exists():
                man = json.loads(man_path.read_text(encoding="utf-8"))
                manifest_info.update({
                    "sid_sha256_match": man.get("sid_sha256") == sid_sha_actual,
                    "rewritten_from_checkpoint": man.get("rewritten_from_checkpoint"),
                    "original_differing_items": man.get("original_differing_items"),
                    "differing_items": man.get("differing_items"),
                    "tokens_match": man.get("tokens_match"),
                })
                if man.get("sid_sha256") != sid_sha_actual:
                    arm_issues.append({
                        "field": "manifest.sid_sha256",
                        "recorded": man.get("sid_sha256"),
                        "actual": sid_sha_actual,
                    })
            backup_files = sorted(p.name for p in sid_path.parent.glob("*backup*"))
            manifest_info["backup_files"] = backup_files

        # Target file sha check (no content digest recompute in this scope audit).
        target_info = sp.get("target") or {}
        target_path = resolve_recorded(target_info.get("path"))
        target_exists = bool(target_path and target_path.exists())
        target_sha_actual = sha256_file(target_path) if target_exists else None
        target_sha_match = bool(target_exists and target_sha_actual == target_info.get("sha256"))
        if not target_sha_match:
            arm_issues.append({
                "field": "target.sha256",
                "recorded": target_info.get("sha256"),
                "actual": target_sha_actual,
            })

        # Stage3 layer_hits/full-rate consistency.
        full_rate_diff = None
        if n_eval and isinstance(layer_hits.get("full"), (int, float)) and isinstance(metrics.get("test_R@10"), (int, float)):
            full_rate_diff = abs(layer_hits["full"] / n_eval - metrics["test_R@10"])
            if full_rate_diff > 1e-9:
                arm_issues.append({
                    "field": "stage3.full_over_n_eval_vs_R@10",
                    "layer_hits_full": layer_hits["full"],
                    "n_eval": n_eval,
                    "metrics_test_R@10": metrics["test_R@10"],
                    "diff": full_rate_diff,
                })

        builder_stats = extract_builder_stats(result_obj)
        # Prefer target sha inherited builder stats when this arm shares a frozen target.
        target_sha = target_info.get("sha256")
        target_fusion_header = target_info.get("fusion") if isinstance(target_info.get("fusion"), dict) else None
        if builder_stats is None and target_fusion_header is not None:
            builder_stats = dict(target_fusion_header)

        rec: dict[str, Any] = {
            "version": version,
            "file": str(result_path.relative_to(REPO)),
            "arm": arm,
            "scope_category": category,
            "scope_description": CATEGORY_DESCRIPTIONS.get(category, "unclassified"),
            "stage3": {
                "R@5": metrics.get("test_R@5"),
                "R@10": metrics.get("test_R@10"),
                "NDCG@10": metrics.get("test_NDCG@10"),
                "n_eval": n_eval,
                "full_hits": layer_hits.get("full"),
                "L1": layer_hits.get("L1"),
                "L2": layer_hits.get("L2"),
                "L3": layer_hits.get("L3"),
                "full_rate_diff": full_rate_diff,
            },
            "stage2": {
                "run_id": sp.get("run_id"),
                "sid_sha256": sid_sha_expected,
                "sid_sha_match": sid_sha_match,
                "sid_exists": sid_exists,
                "target_sha256": target_sha,
                "target_exists": target_exists,
                "target_sha_match": target_sha_match,
                "computed_catalogue": computed_metrics,
                "metric_record_mismatches": metric_record_mismatches,
                "secondary_metric_anomalies": arm_secondary_metric_anomalies,
                "max_bucket_definition": max_bucket_definition,
                "builder_ranking_stats": builder_stats,
                "implementation": result_obj.get("implementation"),
                "target_space": (sp.get("stage2_dynamics") or {}).get("target_space"),
                "manifest": manifest_info,
            },
        }
        records[version] = rec

        if arm_issues or metric_record_mismatches:
            integrity_issues.append({"version": version, "arm": arm, "issues": arm_issues, "metric_record_mismatches": metric_record_mismatches})
        if arm_secondary_metric_anomalies:
            secondary_metric_anomalies.append({
                "version": version,
                "arm": arm,
                "anomalies": arm_secondary_metric_anomalies,
            })
        if manifest_info.get("exists") and (
            manifest_info.get("rewritten_from_checkpoint") is True
            or manifest_info.get("original_differing_items") not in (0, None)
            or manifest_info.get("differing_items") not in (0, None)
        ):
            export_anomalies.append({
                "version": version,
                "arm": arm,
                **{k: manifest_info.get(k) for k in (
                    "rewritten_from_checkpoint", "original_differing_items",
                    "differing_items", "tokens_match",
                )},
            })

    # Inherit builder stats for arms with shared frozen target if missing locally.
    target_stat_sources: dict[str, tuple[str, dict[str, Any]]] = {}
    for version, rec in records.items():
        stats = rec["stage2"]["builder_ranking_stats"]
        tsha = rec["stage2"]["target_sha256"]
        if stats and tsha and tsha not in target_stat_sources:
            target_stat_sources[tsha] = (version, stats)
    for version, rec in records.items():
        if rec["stage2"]["builder_ranking_stats"] is None:
            tsha = rec["stage2"]["target_sha256"]
            if tsha in target_stat_sources:
                src_version, src_stats = target_stat_sources[tsha]
                rec["stage2"]["builder_ranking_stats_inherited_from"] = src_version
                rec["stage2"]["builder_ranking_stats"] = src_stats

    # Summary tables.
    def slim(rec: dict[str, Any]) -> dict[str, Any]:
        stats = rec["stage2"].get("builder_ranking_stats") or {}
        return {
            "version": rec["version"],
            "arm": rec["arm"],
            "scope_category": rec["scope_category"],
            "R@10": rec["stage3"].get("R@10"),
            "R@5": rec["stage3"].get("R@5"),
            "NDCG@10": rec["stage3"].get("NDCG@10"),
            "full_hits": rec["stage3"].get("full_hits"),
            "outer_validation_top10": stats.get("outer_validation_top10"),
            "training_top10": stats.get("training_top10"),
            "builder_effective_rank": stats.get("effective_rank"),
            "export_rewritten": (rec["stage2"].get("manifest") or {}).get("rewritten_from_checkpoint"),
        }

    all_sorted = sorted(records.values(), key=lambda r: r["stage3"].get("R@10") or -1.0, reverse=True)
    ranking_only_sorted = [r for r in all_sorted if r["scope_category"] == "ranking_only"]
    readout_sorted = [r for r in all_sorted if r["scope_category"] == "readout_hyperbolic"]
    best_by_category: dict[str, Any] = {}
    for cat in sorted(category_counts):
        items = [r for r in all_sorted if r["scope_category"] == cat]
        if items:
            best_by_category[cat] = slim(items[0])

    v3_rec = records.get("v3")
    v41_rec = records.get("v41_hyperbolic")
    v41_vs_v3 = None
    if v3_rec and v41_rec:
        v41_vs_v3 = {
            "v41_R@10": v41_rec["stage3"]["R@10"],
            "v3_R@10": v3_rec["stage3"]["R@10"],
            "R@10_delta_pp": (v41_rec["stage3"]["R@10"] - v3_rec["stage3"]["R@10"]) * 100.0,
            "R@5_delta_pp": (v41_rec["stage3"]["R@5"] - v3_rec["stage3"]["R@5"]) * 100.0,
            "NDCG@10_delta_pp": (v41_rec["stage3"]["NDCG@10"] - v3_rec["stage3"]["NDCG@10"]) * 100.0,
            "full_hits_delta": v41_rec["stage3"]["full_hits"] - v3_rec["stage3"]["full_hits"],
        }

    # Correspondence between target-builder validation diagnostics and Stage3 in ranking-only arms.
    rank_corr_rows = [
        (r["stage2"]["builder_ranking_stats"].get("outer_validation_top10"),
         r["stage2"]["builder_ranking_stats"].get("training_top10"),
         r["stage3"].get("R@10"))
        for r in ranking_only_sorted
        if r["stage2"].get("builder_ranking_stats")
        and r["stage2"]["builder_ranking_stats"].get("outer_validation_top10") is not None
        and r["stage2"]["builder_ranking_stats"].get("training_top10") is not None
        and r["stage3"].get("R@10") is not None
    ]
    correlations = {
        "outer_validation_top10_vs_R@10": spearman_report(
            [row[0] for row in rank_corr_rows],
            [row[2] for row in rank_corr_rows],
        ),
        "training_top10_vs_R@10": spearman_report(
            [row[1] for row in rank_corr_rows],
            [row[2] for row in rank_corr_rows],
        ),
    }

    # Existing Stage4 collect summaries for v41 and v75 vs v3.
    stage4_evidence: dict[str, Any] = {}
    for label, arm in (("v41_vs_v3", "TIGER_2018_motifgraphsid_v41_hyperbolic_rq"),
                       ("v75_vs_v3", "TIGER_2018_motifgraphsid_v75_hyperbolic_rq")):
        bundles = sorted(glob.glob(str(RESULT_DIR / "stage4" / arm / "TIGER_2018_motifgraphsid_v3_rq" / "*" / "collect.json")))
        if bundles:
            stage4_evidence[label] = stage4_summary(Path(bundles[-1]))

    summary = {
        "result_files_discovered": len(files),
        "audited_arms": len(records),
        "legacy_skipped": legacy_skipped,
        "scope_category_counts": category_counts,
        "scope_classification_rule": {
            "baseline_euclidean": sorted(BASELINE_VERSIONS),
            "readout_hyperbolic": sorted(READOUT_HYPERBOLIC_VERSIONS),
            "quantization_hyperbolic": sorted(QUANTIZATION_HYPERBOLIC_VERSIONS),
            "target_transform_hyperbolic": sorted(TARGET_TRANSFORM_HYPERBOLIC_VERSIONS),
            "ranking_only": "all other provenance-bearing MotifGraphSID versions (v6-v48, v70)",
        },
        "integrity_issues_count": len(integrity_issues),
        "integrity_issues": integrity_issues,
        "secondary_metric_anomalies_count": len(secondary_metric_anomalies),
        "secondary_metric_anomalies": secondary_metric_anomalies,
        "metric_definition_notes": metric_definition_notes,
        "export_anomalies": export_anomalies,
        "best_by_category": best_by_category,
        "overall_top15": [slim(r) for r in all_sorted[:15]],
        "ranking_only_top15": [slim(r) for r in ranking_only_sorted[:15]],
        "readout_hyperbolic_top5": [slim(r) for r in readout_sorted[:5]],
        "v41_vs_v3_test": v41_vs_v3,
        "ranking_only_builder_ranking_correlations": correlations,
        "stage4_evidence": stage4_evidence,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "prompt_update_commit": "6406abb89008b01eda1523c340f2e9f5aa4af529",
            "no_formal_training": True,
            "no_parquet_labels_read": True,
        },
    }

    payload = {
        "schema": "motifgraphsid.next_item_ranking_scope_audit/1",
        "round": 84,
        "summary": summary,
        "arms": records,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(OUT_JSON))
    print("sha256", sha256_file(OUT_JSON))
    print("files", len(files), "audited", len(records), "legacy_skipped", len(legacy_skipped))
    print("scope_counts", category_counts)
    print("integrity_issues", len(integrity_issues), "secondary_metric_anomalies", len(secondary_metric_anomalies), "export_anomalies", len(export_anomalies))
    print("metric_definition_notes", json.dumps({k: v if k != "max_bucket_definition_versions" else {kk: len(vv) for kk, vv in v.items()} for k, v in metric_definition_notes.items()}, ensure_ascii=False))
    print("best_by_category", json.dumps(best_by_category, ensure_ascii=False))
    print("v41_vs_v3", json.dumps(v41_vs_v3, ensure_ascii=False))
    print("correlations", json.dumps(correlations, ensure_ascii=False))
    print("ranking_only_top10", json.dumps([slim(r) for r in ranking_only_sorted[:10]], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
