#!/usr/bin/env python3
"""v81 diagnostic: in-scope ranking-only held-out ranking signal attribution.

Diagnostic-only; no formal training, no parquet label reads. Uses saved
MotifGraphSID result JSONs, frozen target coordinate arrays (catalog-only
geometry), persisted builder ranking diagnostics, and existing Stage4 collect
bundles (validation paired / SID layers / target geometry).
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
RESULT_DIR = SCRIPT_DIR
OUT_JSON = RESULT_DIR / "V81_RANKING_SIGNAL_ATTRIBUTION.json"

sys.path.insert(0, str(SCRIPT_DIR))
from audit_v80_next_item_ranking_scope import (  # noqa: E402
    category_for_version,
    extract_builder_stats,
    normalize_version,
    resolve_recorded,
    sha256_file,
    spearman_report,
    stage4_summary,
)

TOP_INSCOPE_ARMS = [
    "v41_hyperbolic",
    "v38_hyperbolic",
    "v40_hyperbolic",
    "v29_hyperbolic",
    "v44_hyperbolic",
    "v48_hyperbolic",
    "v70_hyperbolic",
]


def target_geometry(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    coords = np.asarray(z["coords"], dtype=np.float64)
    valid = np.asarray(z["valid"]).astype(bool)
    x = coords[valid]
    n = int(x.shape[0])
    if n == 0:
        return None
    norms = np.linalg.norm(x, axis=1)
    mean_norm = float(norms.mean())
    std_norm = float(norms.std())
    norm_cv = float(std_norm / mean_norm) if mean_norm else None
    # Exact mean pairwise cosine over valid rows via unit-normalized row sum.
    unit = x / np.maximum(norms[:, None], 1e-12)
    sum_unit = unit.sum(axis=0)
    mean_pair_cos = float((sum_unit @ sum_unit - n) / (n * (n - 1))) if n > 1 else None
    xc = x - x.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(xc, compute_uv=False)
    eig = sv ** 2
    total = float(eig.sum())
    effrank = float(total ** 2 / np.sum(eig ** 2)) if total > 0 else None
    top1_var = float(eig.max() / total) if total > 0 else None
    return {
        "items": int(coords.shape[0]),
        "valid_count": n,
        "valid_fraction": float(n / coords.shape[0]),
        "dim": int(coords.shape[1]),
        "norm_mean": mean_norm,
        "norm_std": std_norm,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "norm_cv": norm_cv,
        "mean_pairwise_cos": mean_pair_cos,
        "effective_rank_centered": effrank,
        "top1_variance_fraction_centered": top1_var,
    }


def mechanism_flags(text: str) -> dict[str, bool]:
    t = text.lower()
    return {
        "attention_weighted": bool(re.search(r"attention[-_ ]weighted|attn[-_ ]weighted", t)),
        "reverse_consensus": bool(re.search(r"reverse[-_ ]consensus", t)),
        "dual_geometry": bool(re.search(r"dual[-_ ]geometry", t)),
        "stop_gradient_prototype": bool(re.search(r"stop[-_ ]gradient|stop_gradient_prototypes", t)),
        "radial": bool(re.search(r"radial|per-item log-radius|log_radius|log-radius|entropy-radial|entropy_radial", t)),
        "candidate_table": bool(re.search(r"candidate[_ -]table|candidate table", t)),
        "lorentz_prototype": bool(re.search(r"lorentz.{0,40}prototype|prototype.{0,40}lorentz|hyperbolic prototype", t)),
        "view_fusion": bool(re.search(r"viewfusion|view fusion|motif[- ]view", t)),
    }


def rankdata_safe(values: list[float]) -> np.ndarray:
    from scipy.stats import rankdata  # type: ignore

    return np.asarray(rankdata(np.asarray(values, dtype=np.float64)), dtype=np.float64)


def partial_spearman(x: list[float], y: list[float], controls: list[list[float]]) -> dict[str, Any] | None:
    if len(x) < len(controls) + 4 or not controls:
        return None
    try:
        from scipy.stats import t as t_dist  # type: ignore
    except Exception:
        return None
    n = len(x)
    rx, ry = rankdata_safe(x), rankdata_safe(y)
    design = np.column_stack([rankdata_safe(c) for c in controls] + [np.ones(n)])
    bx, *_ = np.linalg.lstsq(design, rx, rcond=None)
    by, *_ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ bx
    ey = ry - design @ by
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    if denom == 0:
        return None
    r = float(np.dot(ex, ey) / denom)
    df = n - len(controls) - 2
    if abs(r) >= 1.0:
        p = 0.0
    else:
        tv = r * math.sqrt(df / max(1e-15, 1.0 - r * r))
        p = float(2.0 * t_dist.sf(abs(tv), df))
    return {"n": n, "k_controls": len(controls), "partial_spearman_rho": r, "p": p, "df": df}


def standardized_ols(y: list[float], xs: dict[str, list[float]]) -> dict[str, Any] | None:
    if not xs or len(y) < len(xs) + 3:
        return None
    try:
        from scipy.stats import t as t_dist  # type: ignore
    except Exception:
        return None
    n = len(y)
    names = list(xs.keys())
    y_arr = np.asarray(y, dtype=np.float64)
    cols = []
    for name in names:
        col = np.asarray(xs[name], dtype=np.float64)
        std = col.std()
        if std == 0:
            return None
        cols.append((col - col.mean()) / std)
    design = np.column_stack(cols + [np.ones(n)])
    y_mean = y_arr.mean()
    y_std = y_arr.std()
    if y_std == 0:
        return None
    yz = (y_arr - y_mean) / y_std
    beta, *_ = np.linalg.lstsq(design, yz, rcond=None)
    pred = design @ beta
    resid = yz - pred
    rss = float(resid @ resid)
    tss = float(yz @ yz)
    p_count = design.shape[1]
    df = n - p_count
    sigma2 = rss / df
    xtx_inv = np.linalg.pinv(design.T @ design)
    se = np.sqrt(np.maximum(1e-30, np.diag(sigma2 * xtx_inv)))
    coefs: dict[str, Any] = {}
    for idx, name in enumerate(names):
        tv = float(beta[idx] / se[idx])
        coefs[name] = {
            "standardized_beta": float(beta[idx]),
            "se": float(se[idx]),
            "t": tv,
            "p": float(2.0 * t_dist.sf(abs(tv), df)),
        }
    return {
        "n": n,
        "df": df,
        "r2": float(1.0 - rss / tss) if tss > 0 else None,
        "intercept_standardized_y": float(beta[-1]),
        "coefficients": coefs,
    }


def stage4_for_arm(version: str) -> dict[str, Any] | None:
    arm = f"TIGER_2018_motifgraphsid_{version}_rq"
    baseline = "TIGER_2018_motifgraphsid_v3_rq"
    bundles = sorted(glob.glob(str(RESULT_DIR / "stage4" / arm / baseline / "*" / "collect.json")))
    if not bundles:
        return None
    return stage4_summary(Path(bundles[-1]))


def main() -> int:
    files = sorted(RESULT_DIR.glob("STAGE3_RESULT_*.json"))
    ranking_records: dict[str, Any] = {}
    all_versions: list[str] = []

    for result_path in files:
        version = normalize_version(result_path)
        result_obj = json.loads(result_path.read_text(encoding="utf-8"))
        sp = result_obj.get("stage2_provenance")
        if not isinstance(sp, dict) or not sp.get("run_id"):
            continue
        all_versions.append(version)
        if category_for_version(version) != "ranking_only":
            continue
        arm = result_obj.get("arm")
        sr = result_obj.get("stage3_run") or {}
        metrics = sr.get("metrics") or {}
        layer_hits = sr.get("layer_hits") or {}
        target = sp.get("target") or {}
        target_path = resolve_recorded(target.get("path"))
        geom = target_geometry(target_path) if target_path else None
        builder_stats = extract_builder_stats(result_obj)

        # Mechanism text: result JSON implementation + optional mechanism markdown title body.
        impl = str(result_obj.get("implementation") or "")
        mechanism_text = impl
        md_path = RESULT_DIR / f"HYPERBOLIC_MECHANISM_{version.replace('_hyperbolic', '')}.md"
        if md_path.exists():
            mechanism_text += "\n" + md_path.read_text(encoding="utf-8")[:8000]

        rec = {
            "version": version,
            "arm": arm,
            "scope_category": "ranking_only",
            "stage3": {
                "R@5": metrics.get("test_R@5"),
                "R@10": metrics.get("test_R@10"),
                "NDCG@10": metrics.get("test_NDCG@10"),
                "full_hits": layer_hits.get("full"),
                "n_eval": sr.get("n_eval"),
            },
            "builder_ranking_stats": builder_stats,
            "target": {
                "sha256": target.get("sha256"),
                "path": str(target_path) if target_path else None,
                "geometry": geom,
            },
            "mechanism_flags": mechanism_flags(mechanism_text),
            "implementation": impl,
        }
        ranking_records[version] = rec

    # Inherit builder stats for shared frozen targets if an arm lacks direct stats.
    target_stat_sources: dict[str, tuple[str, dict[str, Any]]] = {}
    for version, rec in ranking_records.items():
        stats = rec["builder_ranking_stats"]
        tsha = rec["target"]["sha256"]
        if stats and tsha and tsha not in target_stat_sources:
            target_stat_sources[tsha] = (version, stats)
    for version, rec in ranking_records.items():
        if rec["builder_ranking_stats"] is None:
            tsha = rec["target"]["sha256"]
            if tsha in target_stat_sources:
                src_version, src_stats = target_stat_sources[tsha]
                rec["builder_ranking_stats_inherited_from"] = src_version
                rec["builder_ranking_stats"] = src_stats

    # Complete-case dataset for attribution.
    complete: list[dict[str, Any]] = []
    for rec in ranking_records.values():
        stats = rec["builder_ranking_stats"] or {}
        geom = rec["target"]["geometry"] or {}
        outer = stats.get("outer_validation_top10")
        train = stats.get("training_top10")
        r10 = rec["stage3"].get("R@10")
        eff = geom.get("effective_rank_centered")
        mcos = geom.get("mean_pairwise_cos")
        if None in (outer, train, r10, eff, mcos):
            continue
        complete.append({
            "version": rec["version"],
            "arm": rec["arm"],
            "R@10": float(r10),
            "R@5": float(rec["stage3"]["R@5"]),
            "NDCG@10": float(rec["stage3"]["NDCG@10"]),
            "full_hits": rec["stage3"]["full_hits"],
            "outer_validation_top10": float(outer),
            "training_top10": float(train),
            "target_effective_rank_centered": float(eff),
            "target_mean_pairwise_cos": float(mcos),
            "target_norm_cv": geom.get("norm_cv"),
            "target_top1_variance_fraction": geom.get("top1_variance_fraction_centered"),
            "builder_effective_rank": stats.get("effective_rank"),
            "final_loss": stats.get("final_loss"),
            "initial_loss": stats.get("initial_loss"),
            "mechanism_flags": rec["mechanism_flags"],
        })

    def col(rows: list[dict[str, Any]], key: str) -> list[float]:
        out = []
        for row in rows:
            val = row.get(key)
            if val is not None and isinstance(val, (int, float)) and math.isfinite(float(val)):
                out.append(float(val))
        return out

    x_outer = [r["outer_validation_top10"] for r in complete]
    x_train = [r["training_top10"] for r in complete]
    x_eff = [r["target_effective_rank_centered"] for r in complete]
    x_mcos = [r["target_mean_pairwise_cos"] for r in complete]
    x_normcv = [r["target_norm_cv"] for r in complete if r.get("target_norm_cv") is not None]
    y_r10 = [r["R@10"] for r in complete]

    correlations = {
        "outer_validation_top10_vs_R@10": spearman_report(x_outer, y_r10),
        "training_top10_vs_R@10": spearman_report(x_train, y_r10),
        "target_effective_rank_vs_R@10": spearman_report(x_eff, y_r10),
        "target_mean_pairwise_cos_vs_R@10": spearman_report(x_mcos, y_r10),
        "outer_validation_top10_vs_target_effective_rank": spearman_report(x_outer, x_eff),
        "outer_validation_top10_vs_target_mean_pairwise_cos": spearman_report(x_outer, x_mcos),
        "training_top10_vs_target_effective_rank": spearman_report(x_train, x_eff),
    }
    if len(x_normcv) == len(complete):
        correlations["target_norm_cv_vs_R@10"] = spearman_report(x_normcv, y_r10)

    partial = {
        "outer_val_vs_R10_given_effective_rank": partial_spearman(x_outer, y_r10, [x_eff]),
        "outer_val_vs_R10_given_mean_pairwise_cos": partial_spearman(x_outer, y_r10, [x_mcos]),
        "outer_val_vs_R10_given_training_top10": partial_spearman(x_outer, y_r10, [x_train]),
        "outer_val_vs_R10_given_training_top10_and_effective_rank": partial_spearman(x_outer, y_r10, [x_train, x_eff]),
        "outer_val_vs_R10_given_effrank_and_mean_cos": partial_spearman(x_outer, y_r10, [x_eff, x_mcos]),
    }

    ols = standardized_ols(
        y_r10,
        {
            "outer_validation_top10": x_outer,
            "training_top10": x_train,
            "target_effective_rank_centered": x_eff,
            "target_mean_pairwise_cos": x_mcos,
        },
    )

    # Subgroup check: high vs low target effective rank.
    median_eff = float(np.median(x_eff))
    high_rows = [r for r in complete if r["target_effective_rank_centered"] >= median_eff]
    low_rows = [r for r in complete if r["target_effective_rank_centered"] < median_eff]
    subset = {
        "median_effective_rank": median_eff,
        "high_effrank": {
            "n": len(high_rows),
            "outer_val_vs_R@10": spearman_report(
                [r["outer_validation_top10"] for r in high_rows],
                [r["R@10"] for r in high_rows],
            ),
        },
        "low_effrank": {
            "n": len(low_rows),
            "outer_val_vs_R@10": spearman_report(
                [r["outer_validation_top10"] for r in low_rows],
                [r["R@10"] for r in low_rows],
            ),
        },
    }

    # Top in-scope Stage4 bundle evidence + paired ranking-vs-stage3 association.
    stage4_arms: dict[str, Any] = {}
    for version in TOP_INSCOPE_ARMS:
        bundle = stage4_for_arm(version)
        if bundle is None:
            continue
        rec = ranking_records.get(version)
        if rec is not None:
            rec_s3 = rec["stage3"]
            rec_builder = rec["builder_ranking_stats"] or {}
            rec_geom = rec["target"]["geometry"] or {}
        else:
            rec_s3 = {}
            rec_builder = {}
            rec_geom = {}
        bundle["stage3"] = rec_s3
        bundle["builder_outer_validation_top10"] = rec_builder.get("outer_validation_top10")
        bundle["builder_training_top10"] = rec_builder.get("training_top10")
        bundle["computed_target_geometry"] = rec_geom
        stage4_arms[version] = bundle

    s4_top10_hits = []
    s4_r10 = []
    for version, bundle in stage4_arms.items():
        top10 = ((bundle.get("validation_paired") or {}).get("levels") or {}).get("top10") or {}
        r10 = (bundle.get("stage3") or {}).get("R@10")
        if top10.get("candidate_hits") is not None and r10 is not None:
            s4_top10_hits.append(float(top10["candidate_hits"]))
            s4_r10.append(float(r10))

    stage4_checks = {
        "arms_count": len(stage4_arms),
        "stage4_validation_top10_vs_stage3_R@10": spearman_report(s4_top10_hits, s4_r10),
        "top_arbitration": {
            version: {
                "stage3_R@10": (bundle.get("stage3") or {}).get("R@10"),
                "validation_top10_candidate_hits": (((bundle.get("validation_paired") or {}).get("levels") or {}).get("top10") or {}).get("candidate_hits"),
                "validation_top10_delta_pp": (((bundle.get("validation_paired") or {}).get("levels") or {}).get("top10") or {}).get("delta_pp"),
                "validation_top10_mcnemar_p": (((bundle.get("validation_paired") or {}).get("levels") or {}).get("top10") or {}).get("mcnemar_p"),
                "validation_top10_ci95_pp": (((bundle.get("validation_paired") or {}).get("levels") or {}).get("top10") or {}).get("bootstrap_ci95_pp"),
                "target_overlap_at_10": (bundle.get("target_geometry") or {}).get("neighbor_overlap_at_10_vs_baseline"),
                "target_effrank": ((bundle.get("target_geometry") or {}).get("candidate_geometry") or {}).get("effective_rank"),
                "target_mean_pairwise_cos": ((bundle.get("target_geometry") or {}).get("candidate_geometry") or {}).get("mean_pairwise_cos"),
            }
            for version, bundle in stage4_arms.items()
        },
        "stage4_bundles": {
            version: {
                "bundle_path": bundle.get("bundle_path"),
                "bundle_sha256": bundle.get("bundle_sha256"),
            }
            for version, bundle in stage4_arms.items()
        },
    }

    flag_counts: dict[str, int] = {}
    for rec in ranking_records.values():
        for name, value in rec["mechanism_flags"].items():
            if value:
                flag_counts[name] = flag_counts.get(name, 0) + 1
    flag_outer_means: dict[str, Any] = {}
    for name in sorted(flag_counts):
        yes = [r for r in complete if r.get("mechanism_flags", {}).get(name)]
        no = [r for r in complete if not r.get("mechanism_flags", {}).get(name)]
        if yes and no:
            flag_outer_means[name] = {
                "yes_n": len(yes),
                "no_n": len(no),
                "yes_mean_R@10": float(np.mean([r["R@10"] for r in yes])),
                "no_mean_R@10": float(np.mean([r["R@10"] for r in no])),
                "yes_mean_outer_val_top10": float(np.mean([r["outer_validation_top10"] for r in yes])),
                "no_mean_outer_val_top10": float(np.mean([r["outer_validation_top10"] for r in no])),
            }

    summary = {
        "round": 85,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "no_formal_training": True,
            "no_parquet_labels_read": True,
            "stage4_collect_called": "TIGER_2018_motifgraphsid_v29_hyperbolic_rq vs TIGER_2018_motifgraphsid_v3_rq (exit 0)",
        },
        "ranking_only_arms_count": len(ranking_records),
        "complete_case_n": len(complete),
        "complete_case_versions": [r["version"] for r in complete],
        "correlations": correlations,
        "partial_correlations": partial,
        "standardized_ols_R10": ols,
        "effective_rank_subgroups": subset,
        "stage4_checks": stage4_checks,
        "mechanism_flag_counts": flag_counts,
        "mechanism_flag_outcome_comparison": flag_outer_means,
    }

    payload = {
        "schema": "motifgraphsid.ranking_signal_attribution/1",
        "round": 85,
        "summary": summary,
        "ranking_only_arms": ranking_records,
        "complete_cases": complete,
        "stage4_arms": stage4_arms,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(OUT_JSON))
    print("sha256", sha256_file(OUT_JSON))
    print("ranking_only", len(ranking_records), "complete", len(complete))
    print("correlations", json.dumps(correlations, ensure_ascii=False))
    print("partial", json.dumps(partial, ensure_ascii=False))
    print("ols", json.dumps(ols, ensure_ascii=False))
    print("subsets", json.dumps(subset, ensure_ascii=False))
    print("stage4_checks", json.dumps(stage4_checks, ensure_ascii=False))
    print("flag_counts", json.dumps(flag_counts, ensure_ascii=False))
    print("flag_outcomes", json.dumps(flag_outer_means, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
