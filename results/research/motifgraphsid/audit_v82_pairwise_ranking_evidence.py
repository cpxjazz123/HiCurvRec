#!/usr/bin/env python3
"""v82 diagnostic: direct arm-vs-arm Stage4 paired comparison of in-scope
ranking-only MotifGraphSID consensus/prototype variants.

Diagnostic-only; no formal training, no parquet label reads. Reads existing
Stage4 collect bundles and saved STAGE3_RESULT JSON files.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
RESULT_DIR = SCRIPT_DIR
OUT_JSON = RESULT_DIR / "V82_PAIRWISE_RANKING_EVIDENCE.json"

sys.path.insert(0, str(SCRIPT_DIR))
from audit_v80_next_item_ranking_scope import (  # noqa: E402
    extract_builder_stats,
    normalize_version,
    sha256_file,
    spearman_report,
)

PAIR_SPECS = [
    {
        "candidate": "v39_hyperbolic",
        "baseline": "v38_hyperbolic",
        "family": "consensus_vs_v38",
        "change": "dual Euclidean+hyperbolic reverse consensus",
    },
    {
        "candidate": "v40_hyperbolic",
        "baseline": "v38_hyperbolic",
        "family": "consensus_vs_v38",
        "change": "logit-mean Euclidean reverse consensus",
    },
    {
        "candidate": "v41_hyperbolic",
        "baseline": "v38_hyperbolic",
        "family": "consensus_vs_v38",
        "change": "attention-weighted probability-mean Euclidean reverse consensus",
    },
    {
        "candidate": "v42_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "equal dual-consensus reverse consensus",
    },
    {
        "candidate": "v43_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "attention-weighted logit-consensus teacher",
    },
    {
        "candidate": "v44_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "attention-weighted view-consensus hyperbolic prototypes",
    },
    {
        "candidate": "v45_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "dense dual-row reverse consensus",
    },
    {
        "candidate": "v47_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "asymmetric entropy-radial hyperbolic prototypes",
    },
    {
        "candidate": "v48_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "symmetric entropy-radial hyperbolic prototypes",
    },
    {
        "candidate": "v70_hyperbolic",
        "baseline": "v41_hyperbolic",
        "family": "variant_vs_v41",
        "change": "hyperbolic reverse-consensus consistency",
    },
]


def arm_name(version: str) -> str:
    return f"TIGER_2018_motifgraphsid_{version}_rq"


def find_pair_bundle(candidate: str, baseline: str) -> Path | None:
    pattern = str(
        RESULT_DIR / "stage4" / arm_name(candidate) / arm_name(baseline) / "*" / "collect.json"
    )
    paths = sorted(glob.glob(pattern))
    return Path(paths[-1]) if paths else None


def load_stage3_index() -> tuple[dict[str, Any], dict[str, str]]:
    info: dict[str, Any] = {}
    arm_to_version: dict[str, str] = {}
    for path in sorted(RESULT_DIR.glob("STAGE3_RESULT_*.json")):
        version = normalize_version(path)
        obj = json.loads(path.read_text(encoding="utf-8"))
        arm = obj.get("arm")
        if arm:
            arm_to_version[arm] = version
        sr = obj.get("stage3_run") or {}
        metrics = sr.get("metrics") or {}
        lh = sr.get("layer_hits") or {}
        info[version] = {
            "arm": arm,
            "R@10": metrics.get("test_R@10"),
            "R@5": metrics.get("test_R@5"),
            "NDCG@10": metrics.get("test_NDCG@10"),
            "n_eval": sr.get("n_eval"),
            "full_hits": lh.get("full"),
            "builder_ranking_stats": extract_builder_stats(obj),
        }
    return info, arm_to_version


def delta_or_none(c: Any, b: Any, scale: float = 1.0) -> float | None:
    if c is None or b is None:
        return None
    return (float(c) - float(b)) * scale


def main() -> int:
    stage3, arm_to_version = load_stage3_index()
    pair_records: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []

    for spec in PAIR_SPECS:
        candidate = spec["candidate"]
        baseline = spec["baseline"]
        bundle_path = find_pair_bundle(candidate, baseline)
        if bundle_path is None:
            missing.append({"candidate": candidate, "baseline": baseline})
            continue
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        vp = bundle.get("validation_paired") or {}
        levels = vp.get("levels") or {}
        sl = bundle.get("sid_layers") or {}
        tg = bundle.get("target_geometry") or {}

        c_s3 = stage3.get(candidate) or {}
        b_s3 = stage3.get(baseline) or {}
        c_builder = c_s3.get("builder_ranking_stats") or {}
        b_builder = b_s3.get("builder_ranking_stats") or {}
        c_geom = tg.get("candidate_geometry") or {}
        b_geom = tg.get("baseline_geometry") or {}

        pair = {
            "family": spec["family"],
            "change": spec["change"],
            "candidate": candidate,
            "baseline": baseline,
            "candidate_arm": arm_name(candidate),
            "baseline_arm": arm_name(baseline),
            "bundle_path": str(bundle_path.relative_to(REPO)),
            "bundle_sha256": sha256_file(bundle_path),
            "stage3": {
                "candidate": c_s3,
                "baseline": b_s3,
                "R@10_delta_pp": delta_or_none(c_s3.get("R@10"), b_s3.get("R@10"), 100.0),
                "R@5_delta_pp": delta_or_none(c_s3.get("R@5"), b_s3.get("R@5"), 100.0),
                "NDCG@10_delta_pp": delta_or_none(c_s3.get("NDCG@10"), b_s3.get("NDCG@10"), 100.0),
                "full_hits_delta": (
                    int(c_s3["full_hits"]) - int(b_s3["full_hits"])
                    if c_s3.get("full_hits") is not None and b_s3.get("full_hits") is not None
                    else None
                ),
            },
            "builder": {
                "candidate_outer_val_top10": c_builder.get("outer_validation_top10"),
                "baseline_outer_val_top10": b_builder.get("outer_validation_top10"),
                "outer_val_top10_delta_pp": delta_or_none(
                    c_builder.get("outer_validation_top10"),
                    b_builder.get("outer_validation_top10"),
                    100.0,
                ),
            },
            "validation_paired": {
                "n": vp.get("n_validation_rows"),
                "ks": vp.get("ks"),
                "levels": {
                    k: {
                        "n": (levels.get(k) or {}).get("n"),
                        "candidate_hits": (levels.get(k) or {}).get("candidate_hits"),
                        "baseline_hits": (levels.get(k) or {}).get("baseline_hits"),
                        "candidate_rate": (levels.get(k) or {}).get("candidate_rate"),
                        "baseline_rate": (levels.get(k) or {}).get("baseline_rate"),
                        "delta_pp": (levels.get(k) or {}).get("delta_pp"),
                        "mcnemar_p": (levels.get(k) or {}).get("mcnemar_p"),
                        "bootstrap_ci95_pp": (levels.get(k) or {}).get("bootstrap_ci95_pp"),
                        "discordant": (levels.get(k) or {}).get("discordant"),
                    }
                    for k in ("top10", "top5", "top1")
                },
            },
            "sid_layers": {
                "items_common": sl.get("items_common"),
                "candidate_global": sl.get("candidate_global"),
                "baseline_global": sl.get("baseline_global"),
                "bucket_migration": sl.get("bucket_migration"),
                "L1_collision_delta": delta_or_none(
                    (((sl.get("candidate_global") or {}).get("levels") or {}).get("L1") or {}).get("collision"),
                    (((sl.get("baseline_global") or {}).get("levels") or {}).get("L1") or {}).get("collision"),
                ),
                "L2_collision_delta": delta_or_none(
                    (((sl.get("candidate_global") or {}).get("levels") or {}).get("L2") or {}).get("collision"),
                    (((sl.get("baseline_global") or {}).get("levels") or {}).get("L2") or {}).get("collision"),
                ),
                "L3_collision_delta": delta_or_none(
                    (((sl.get("candidate_global") or {}).get("levels") or {}).get("L3") or {}).get("collision"),
                    (((sl.get("baseline_global") or {}).get("levels") or {}).get("L3") or {}).get("collision"),
                ),
            },
            "target_geometry": {
                "neighbor_overlap_at_10_vs_baseline": tg.get("neighbor_overlap_at_10_vs_baseline"),
                "valid_mask_agreement": tg.get("valid_mask_agreement"),
                "candidate": c_geom,
                "baseline": b_geom,
                "effrank_delta": delta_or_none(c_geom.get("effective_rank"), b_geom.get("effective_rank")),
                "mean_pairwise_cos_delta": delta_or_none(
                    c_geom.get("mean_pairwise_cos"), b_geom.get("mean_pairwise_cos")
                ),
            },
        }
        pair_records.append(pair)

    def get_level_delta(pair: dict[str, Any], level: str) -> float | None:
        return ((pair["validation_paired"]["levels"].get(level) or {}).get("delta_pp"))

    def get_level_p(pair: dict[str, Any], level: str) -> float | None:
        return ((pair["validation_paired"]["levels"].get(level) or {}).get("mcnemar_p"))

    val10_deltas = [get_level_delta(p, "top10") for p in pair_records]
    val5_deltas = [get_level_delta(p, "top5") for p in pair_records]
    r10_deltas = [p["stage3"]["R@10_delta_pp"] for p in pair_records]
    ndcg_deltas = [p["stage3"]["NDCG@10_delta_pp"] for p in pair_records]
    eff_deltas = [p["target_geometry"]["effrank_delta"] for p in pair_records]

    def clean_pairs(xs: list[Any], ys: list[Any]) -> tuple[list[float], list[float]]:
        cx, cy = [], []
        for x, y in zip(xs, ys):
            if x is not None and y is not None:
                cx.append(float(x))
                cy.append(float(y))
        return cx, cy

    def corr(xs: list[Any], ys: list[Any]) -> dict[str, Any] | None:
        cx, cy = clean_pairs(xs, ys)
        return spearman_report(cx, cy)

    sign_agree = 0
    sign_total = 0
    for pair in pair_records:
        v = get_level_delta(pair, "top10")
        s = pair["stage3"].get("R@10_delta_pp")
        if v is None or s is None or v == 0 or s == 0:
            continue
        sign_total += 1
        if (v > 0) == (s > 0):
            sign_agree += 1

    rank_consistent_improvements = []
    for pair in pair_records:
        v10 = get_level_delta(pair, "top10") or 0.0
        v5 = get_level_delta(pair, "top5") or 0.0
        p10 = get_level_p(pair, "top10")
        s10 = pair["stage3"].get("R@10_delta_pp") or 0.0
        s_ndcg = pair["stage3"].get("NDCG@10_delta_pp") or 0.0
        if v10 > 0 and p10 is not None and p10 < 0.05 and s10 > 0:
            rank_consistent_improvements.append({
                "candidate": pair["candidate"],
                "baseline": pair["baseline"],
                "val_top10_delta_pp": v10,
                "val_top10_p": p10,
                "val_top5_delta_pp": v5,
                "stage3_R@10_delta_pp": s10,
                "stage3_NDCG_delta_pp": s_ndcg,
            })

    summary = {
        "round": 86,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "no_formal_training": True,
            "no_parquet_labels_read": True,
            "required_stage4_mcp_call": (
                "mcp__stage4_validation_paired --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq "
                "--baseline TIGER_2018_motifgraphsid_v38_hyperbolic_rq (exit 0)"
            ),
        },
        "pairs_requested": len(PAIR_SPECS),
        "pairs_audited": len(pair_records),
        "missing_pairs": missing,
        "pairwise_correlations": {
            "validation_top10_delta_vs_stage3_R@10_delta": corr(val10_deltas, r10_deltas),
            "validation_top10_delta_vs_stage3_NDCG_delta": corr(val10_deltas, ndcg_deltas),
            "validation_top5_delta_vs_stage3_R@10_delta": corr(val5_deltas, r10_deltas),
            "builder_outer_val_top10_delta_vs_stage3_R@10_delta": corr(
                [p["builder"].get("outer_val_top10_delta_pp") for p in pair_records], r10_deltas
            ),
            "target_effrank_delta_vs_stage3_R@10_delta": corr(eff_deltas, r10_deltas),
        },
        "sign_concordance": {
            "validation_top10_sign_equals_stage3_R@10_sign": sign_agree,
            "total_nonzero_pairs": sign_total,
        },
        "rank_consistent_improvements": rank_consistent_improvements,
        "pairs_by_family": {
            "consensus_vs_v38": [p for p in pair_records if p["family"] == "consensus_vs_v38"],
            "variant_vs_v41": [p for p in pair_records if p["family"] == "variant_vs_v41"],
        },
    }

    payload = {
        "schema": "motifgraphsid.pairwise_ranking_evidence/1",
        "round": 86,
        "summary": summary,
        "pairs": pair_records,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(OUT_JSON))
    print("sha256", sha256_file(OUT_JSON))
    print("pairs_audited", len(pair_records), "missing", len(missing))
    print("correlations", json.dumps(summary["pairwise_correlations"], ensure_ascii=False))
    print("sign_concordance", json.dumps(summary["sign_concordance"], ensure_ascii=False))
    print("rank_consistent_improvements", json.dumps(rank_consistent_improvements, ensure_ascii=False))
    for p in pair_records:
        lv = p["validation_paired"]["levels"]
        print(
            f"{p['candidate']:15s} vs {p['baseline']:15s} | "
            f"S3 R10 d={p['stage3']['R@10_delta_pp']:+.4f}pp NDCG d={p['stage3']['NDCG@10_delta_pp']:+.4f}pp | "
            f"val top10={lv['top10']['candidate_hits']} vs {lv['top10']['baseline_hits']} d={lv['top10']['delta_pp']:+.4f}pp p={lv['top10']['mcnemar_p']:.3g} | "
            f"val top5 d={lv['top5']['delta_pp']:+.4f}pp p={lv['top5']['mcnemar_p']:.3g} | "
            f"val top1 d={lv['top1']['delta_pp']:+.4f}pp | "
            f"cand eff={p['target_geometry']['candidate'].get('effective_rank'):.2f} base eff={p['target_geometry']['baseline'].get('effective_rank'):.2f} "
            f"overlap={p['target_geometry']['neighbor_overlap_at_10_vs_baseline']:.4f} "
            f"L1/L2/L3 coll d=({p['sid_layers']['L1_collision_delta']:+.4f},{p['sid_layers']['L2_collision_delta']:+.4f},{p['sid_layers']['L3_collision_delta']:+.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
