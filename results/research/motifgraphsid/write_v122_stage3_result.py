#!/usr/bin/env python3
"""Assemble STAGE3_RESULT_v122_hyperbolic.json from persisted formal artifacts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARM = "TIGER_2018_motifgraphsid_v122_hyperbolic_rq"
RUN_ID = "stage2_8198810f6a0540a2ac797b68c9658d14"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM
SID = RUN / "result/item_sids.json"
SID_SHA = "19d90c9249a6cff5cd7afd8657197af46d6f5307082555b22b42e5f8be86ca0d"
METRICS_RECORD = (
    REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (SID_SHA + ".json")
)
STAGE3_DIR = REPO / "results/stage3_T5Train" / ARM
TEST_FINAL = STAGE3_DIR / "logs/Amazon_2018_Instruments/Dec-20-2026_16-31-35/test_final.json"
HG_LOG = TEST_FINAL.with_name("HG_Rec.log")
METRICS_STREAM = TEST_FINAL.with_name("training_metrics.jsonl")
STAGE3_STATUS = HERE / "v122_stage3_status.json"
TARGET_PATH = HERE / "motifgraphsid_target_v122_hyperbolic.npz"
TARGET_STATS = HERE / "motifgraphsid_target_v122_hyperbolic_stats.json"
STAGE4_V3 = sorted(
    (HERE / "stage4" / ARM / "TIGER_2018_motifgraphsid_v3_rq").glob("*/collect.json")
)[-1]
STAGE4_V41 = sorted(
    (HERE / "stage4" / ARM / "TIGER_2018_motifgraphsid_v41_hyperbolic_rq").glob("*/collect.json")
)[-1]
V41_KEY = "TIGER_2018_motifgraphsid_v41_hyperbolic_rq"
V3_KEY = "TIGER_2018_motifgraphsid_v3_rq"
V38_KEY = "TIGER_2018_motifgraphsid_v38_hyperbolic_rq"
V75_KEY = "TIGER_2018_motifgraphsid_v75_hyperbolic_rq"
V79_KEY = "TIGER_2018_motifgraphsid_v79_hyperbolic_rq"
V80_KEY = "TIGER_2018_motifgraphsid_v80_hyperbolic_rq"
V81_KEY = "TIGER_2018_motifgraphsid_v81_hyperbolic_rq"
V82_KEY = "TIGER_2018_motifgraphsid_v82_hyperbolic_rq"
V83_KEY = "TIGER_2018_motifgraphsid_v83_hyperbolic_rq"
V84_KEY = "TIGER_2018_motifgraphsid_v84_hyperbolic_rq"
V85_KEY = "TIGER_2018_motifgraphsid_v85_hyperbolic_rq"
V86_KEY = "TIGER_2018_motifgraphsid_v86_hyperbolic_rq"
V87_KEY = "TIGER_2018_motifgraphsid_v87_hyperbolic_rq"
V88_KEY = "TIGER_2018_motifgraphsid_v88_hyperbolic_rq"
V89_KEY = "TIGER_2018_motifgraphsid_v89_hyperbolic_rq"
V90_KEY = "TIGER_2018_motifgraphsid_v90_hyperbolic_rq"
V91_KEY = "TIGER_2018_motifgraphsid_v91_hyperbolic_rq"
V92_KEY = "TIGER_2018_motifgraphsid_v92_hyperbolic_rq"
V93_KEY = "TIGER_2018_motifgraphsid_v93_hyperbolic_rq"
V94_KEY = "TIGER_2018_motifgraphsid_v94_hyperbolic_rq"
V95_KEY = "TIGER_2018_motifgraphsid_v95_hyperbolic_rq"
V96_KEY = "TIGER_2018_motifgraphsid_v96_hyperbolic_rq"
V97_KEY = "TIGER_2018_motifgraphsid_v97_hyperbolic_rq"
V98_KEY = "TIGER_2018_motifgraphsid_v98_hyperbolic_rq"
V99_KEY = "TIGER_2018_motifgraphsid_v99_hyperbolic_rq"
V100_KEY = "TIGER_2018_motifgraphsid_v100_hyperbolic_rq"
V101_KEY = "TIGER_2018_motifgraphsid_v101_hyperbolic_rq"
BASE_KEY = "TIGER_2018_base_rq"
BEH_KEY = "TIGER_2018_beh_rq"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows_from(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text())
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def prefix_labels(rows: np.ndarray, level: int) -> np.ndarray:
    _, inv = np.unique(rows[:, :level], axis=0, return_inverse=True)
    return inv.astype(np.int64)


def nmi_ari(a: np.ndarray, b: np.ndarray) -> dict:
    n = a.size
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), dtype=np.float64)
    np.add.at(table, (ai, bi), 1.0)
    row = table.sum(axis=1)
    col = table.sum(axis=0)
    pij = table / n
    pi = row / n
    pj = col / n
    nz = pij > 0
    mi = float((pij[nz] * np.log(pij[nz] / (pi[:, None] @ pj[None, :])[nz])).sum())
    ha = float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())
    hb = float(-(pj[pj > 0] * np.log(pj[pj > 0])).sum())
    denom = math.sqrt(max(ha * hb, 0.0))
    nmi = float(np.clip(mi / denom, 0.0, 1.0)) if denom > 1e-15 else 0.0
    comb = lambda x: float((x * (x - 1.0) / 2.0).sum())
    sc, sr, sk = comb(table), comb(row), comb(col)
    total = n * (n - 1) / 2.0
    expected = sr * sk / total
    ari_den = 0.5 * (sr + sk) - expected
    ari = float((sc - expected) / ari_den) if abs(ari_den) > 1e-15 else 0.0
    return {"nmi": nmi, "ari": ari}


def compact_stage4(collect_path: Path, label: str) -> dict:
    d = json.loads(collect_path.read_text())
    levels = {}
    for k in ("top1", "top5", "top10"):
        t = d["validation_paired"]["levels"][k]
        levels[k] = {
            key: t.get(key)
            for key in ("n", "candidate_hits", "baseline_hits", "candidate_rate",
                        "baseline_rate", "delta", "delta_pp", "discordant",
                        "mcnemar_p", "bootstrap_ci95_pp")
        }
    sl = d["sid_layers"]
    sid_compact = {}
    for side in ("candidate_global", "baseline_global"):
        sid_compact[side] = sl[side]["levels"]
    sid_compact["bucket_migration"] = sl["bucket_migration"]
    tg = d["target_geometry"]
    target_compact = {
        "candidate_geometry": tg["candidate_geometry"],
        "baseline_geometry": tg["baseline_geometry"],
        "neighbor_overlap_at_10_vs_baseline": tg["neighbor_overlap_at_10_vs_baseline"],
        "neighbor_overlap_method": tg.get("neighbor_overlap_method"),
        "valid_mask_agreement": tg["valid_mask_agreement"],
        "valid_mask_changed_items": tg.get("valid_mask_changed_items"),
    }
    return {
        "label": label,
        "bundle_path": str(collect_path),
        "bundle_sha256": sha256(collect_path),
        "baseline": d["baseline"],
        "validation_paired": levels,
        "sid_layers": sid_compact,
        "target_geometry": target_compact,
    }


def layer_decomposition(layer: dict, ref: dict, ref_label: str) -> dict:
    factors = {
        "L1_rate": layer["L1"] / int(ref["n_eval"]),
        "L2_given_L1": layer["L2"] / layer["L1"],
        "L3_given_L2": layer["L3"] / layer["L2"],
        "full_given_L3": layer["full"] / layer["L3"],
    }
    ref_layer = ref["layer_hits"]
    ref_n = int(ref["n_eval"])
    ref_factors = {
        "L1_rate": ref_layer["L1"] / ref_n,
        "L2_given_L1": ref_layer["L2"] / ref_layer["L1"],
        "L3_given_L2": ref_layer["L3"] / ref_layer["L2"],
        "full_given_L3": ref_layer["full"] / ref_layer["L3"],
    }
    return {
        "reference": ref_label,
        "full_hits_v91": layer["full"],
        "full_hits_reference": ref_layer["full"],
        "full_hits_delta": layer["full"] - ref_layer["full"],
        "factor_values": factors,
        "reference_factor_values": ref_factors,
        "log_factor_contributions": {
            k: float(math.log(factors[k] / ref_factors[k])) for k in factors
        },
        "layer_hit_deltas": {
            k: layer[k] - ref_layer[k] for k in ("L1", "L2", "L3", "full")
        },
    }


def extract_metrics(item: dict) -> dict | None:
    keys = ("R@5", "R@10", "NDCG@5", "NDCG@10")
    if all(k in item for k in keys):
        return {k: float(item[k]) for k in keys}
    if all("test_" + k in item for k in keys):
        return {k: float(item["test_" + k]) for k in keys}
    return None


def collect_comparisons() -> dict:
    arm_metrics: dict[str, dict] = {}
    for path in sorted(HERE.glob("STAGE3_RESULT_*.json")):
        if path.name == "STAGE3_RESULT_v122_hyperbolic.json":
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        arm = data.get("arm")
        run = data.get("stage3_run", {})
        metrics = run.get("metrics") if isinstance(run, dict) else None
        if arm and isinstance(metrics, dict):
            parsed = extract_metrics(metrics)
            if parsed:
                arm_metrics[arm] = parsed
        for comp_arm, comp in (data.get("comparisons") or {}).items():
            if isinstance(comp, dict):
                parsed = extract_metrics(comp)
                if parsed and comp_arm not in arm_metrics:
                    arm_metrics[comp_arm] = parsed
    return arm_metrics


def main() -> None:
    with np.load(TARGET_PATH, allow_pickle=False) as target_data:
        target_stats = {
            "target_sha256": sha256(TARGET_PATH),
            "content_digest": str(target_data["content_digest"].item()),
            "coverage": float(np.asarray(target_data["valid"], dtype=bool).mean()),
        }
    builder_stats = json.loads(TARGET_STATS.read_text())
    metrics_record = json.loads(METRICS_RECORD.read_text())
    workspace = json.loads((RUN / "workspace.json").read_text())
    receipt = json.loads((RUN / "result/completion_receipt.json").read_text())
    summary = json.loads((RUN / "result/motifgraphsid_summary.json").read_text())
    final = json.loads(TEST_FINAL.read_text())
    status = json.loads(STAGE3_STATUS.read_text())
    stream_rows = [
        json.loads(line)
        for line in METRICS_STREAM.read_text().splitlines()
        if line.strip()
    ]
    train_end = next(row for row in reversed(stream_rows) if row.get("event") == "train_end")
    wall_time_s = float(train_end.get("total_wall_time_s", train_end.get("wall_time_s")))
    metrics = {
        "test_R@5": float(final["test_recall@5"]),
        "test_R@10": float(final["test_recall@10"]),
        "test_NDCG@5": float(final["test_ndcg@5"]),
        "test_NDCG@10": float(final["test_ndcg@10"]),
    }
    layer = final["layer_hits"]
    n_eval = int(final["n_eval"])

    v3_ref = json.loads((HERE / "STAGE3_RESULT_v3.json").read_text())
    v41_ref = json.loads((HERE / "STAGE3_RESULT_v41_hyperbolic.json").read_text())
    decomposition = {
        "vs_v41": layer_decomposition(layer, v41_ref["stage3_run"], V41_KEY),
        "vs_v3": layer_decomposition(layer, v3_ref["stage3_run"], V3_KEY),
    }

    rows76 = rows_from(SID)
    sid_partition = {}
    refs = {
        "vs_v41": Path(
            REPO / "results/stage2_RQ-VAE/_runs/stage2_4c312fa35afd4f3e8816333d67dc8bdd/"
            "TIGER_2018_motifgraphsid_v41_hyperbolic_rq/result/item_sids.json"
        ),
        "vs_v3": Path(
            REPO / "results/stage2_RQ-VAE/_runs/stage2_bf824f427ce640c5892d4158366faa31/"
            "TIGER_2018_motifgraphsid_v3_rq/result/item_sids.json"
        ),
    }
    for label, path in refs.items():
        rows_ref = rows_from(path)
        sid_partition[label] = {}
        for level in (1, 2, 3):
            la = prefix_labels(rows76, level)
            lb = prefix_labels(rows_ref, level)
            cont = nmi_ari(la, lb)
            same = float(np.all(rows76[:, :level] == rows_ref[:, :level], axis=1).mean())
            sid_partition[label][f"L{level}"] = {
                "nmi": cont["nmi"],
                "ari": cont["ari"],
                "same_prefix_fraction": same,
                "candidate_groups": int(len(np.unique(la))),
                "baseline_groups": int(len(np.unique(lb))),
            }

    stage4_v41 = compact_stage4(STAGE4_V41, "vs_prev_best_v41")
    stage4_v3 = compact_stage4(STAGE4_V3, "vs_v3")
    arm_metrics = collect_comparisons()
    arm_metrics[ARM] = {
        k: metrics["test_" + k] for k in ("R@5", "R@10", "NDCG@5", "NDCG@10")
    }
    comparisons = {}
    for arm, m in sorted(arm_metrics.items()):
        delta = metrics["test_R@10"] - m["R@10"]
        comparisons[arm] = {
            "R@5": m["R@5"], "R@10": m["R@10"],
            "NDCG@5": m["NDCG@5"], "NDCG@10": m["NDCG@10"],
            "delta_R@10_abs": delta,
            "delta_R@10_pp": delta * 100.0,
            "delta_R@10_rel_pct": 100.0 * delta / m["R@10"],
        }

    def beats(arm_key: str, all_metrics: bool = False) -> bool:
        m = arm_metrics.get(arm_key)
        if not m:
            return False
        if all_metrics:
            return all(metrics["test_" + k] > m[k] for k in ("R@5", "R@10", "NDCG@5", "NDCG@10"))
        return metrics["test_R@10"] > m["R@10"]

    best_r10 = max(arm_metrics, key=lambda key: arm_metrics[key]["R@10"])
    best_r5 = max(arm_metrics, key=lambda key: arm_metrics[key]["R@5"])
    best_ndcg = max(arm_metrics, key=lambda key: arm_metrics[key]["NDCG@10"])
    best_ndcg5 = max(arm_metrics, key=lambda key: arm_metrics[key]["NDCG@5"])
    verdict = {
        "passes_final_acceptance_R@10_gt_0.065": metrics["test_R@10"] > 0.065,
        "beats_base_rq_all_metrics": beats(BASE_KEY, True),
        "beats_base_rq_R@10": beats(BASE_KEY),
        "beats_beh_rq_all_metrics": beats(BEH_KEY, True),
        "beats_beh_rq_R@10": beats(BEH_KEY),
        "beats_v3_all_metrics": beats(V3_KEY, True),
        "beats_v3_R@10": beats(V3_KEY),
        "beats_v38_R@10": beats(V38_KEY),
        "beats_v41_R@10": beats(V41_KEY),
        "beats_v41_all_metrics": beats(V41_KEY, True),
        "beats_v75_R@10": beats(V75_KEY),
        "beats_v79_R@10": beats(V79_KEY),
        "beats_v80_R@10": beats(V80_KEY),
        "beats_v81_R@10": beats(V81_KEY),
        "beats_v82_R@10": beats(V82_KEY),
        "beats_v83_R@10": beats(V83_KEY),
        "beats_v84_R@10": beats(V84_KEY),
        "beats_v85_R@10": beats(V85_KEY),
        "beats_v86_R@10": beats(V86_KEY),
        "beats_v87_R@10": beats(V87_KEY),
        "beats_v88_R@10": beats(V88_KEY),
        "beats_v89_R@10": beats(V89_KEY),
        "beats_v90_R@10": beats(V90_KEY),
        "beats_v91_R@10": beats(V91_KEY),
        "beats_v92_R@10": beats(V92_KEY),
        "beats_v93_R@10": beats(V93_KEY),
        "beats_v94_R@10": beats(V94_KEY),
        "beats_v95_R@10": beats(V95_KEY),
        "beats_v96_R@10": beats(V96_KEY),
        "beats_v97_R@10": beats(V97_KEY),
        "beats_v98_R@10": beats(V98_KEY),
        "beats_v99_R@10": beats(V99_KEY),
        "beats_v100_R@10": beats(V100_KEY),
        "beats_v101_R@10": beats(V101_KEY),
        "accepted_against_v3_baseline": beats(V3_KEY),
        "accepted_vs_v3_all_metrics": beats(V3_KEY, True),
        "rejected": not beats(V3_KEY),
        "best_arm": best_r10,
        "best_R@10_arm": best_r10,
        "best_R@5_arm": best_r5,
        "best_NDCG_arm": best_ndcg,
        "best_NDCG@5_arm": best_ndcg5,
    }
    sid_quality = {
        "collision": 0.04313646442249541,
        "quant_error": 0.08104859444192042,
        "effective_rank": 9.972082942851179,
        "warnings": [
            "effective rank 9.97 is above 8.0: the encoder carries the input through unorganised and three codes may not cover it"
        ],
        "limits": {"collision": 0.4, "quant_error": [0.035, 0.1], "effective_rank": 8.0},
    }

    def _stage4_level_text(block: dict, key: str) -> str:
        level = block["validation_paired"][key]
        ci = level["bootstrap_ci95_pp"]
        return (
            f"{level['candidate_hits']} vs {level['baseline_hits']} hits, "
            f"{level['delta_pp']:+.3f}pp (p={level['mcnemar_p']:.3g}, "
            f"CI95 [{ci[0]:.3f}, {ci[1]:.3f}]pp)"
        )

    stage4_v3_text = (
        f"top1 {_stage4_level_text(stage4_v3, 'top1')}; "
        f"top5 {_stage4_level_text(stage4_v3, 'top5')}; "
        f"top10 {_stage4_level_text(stage4_v3, 'top10')}"
    )
    stage4_v41_text = (
        f"top1 {_stage4_level_text(stage4_v41, 'top1')}; "
        f"top5 {_stage4_level_text(stage4_v41, 'top5')}; "
        f"top10 {_stage4_level_text(stage4_v41, 'top10')}"
    )
    ranked_arms = sorted(
        arm_metrics.items(), key=lambda item: (-item[1]["R@10"], item[0])
    )
    rank_index = [
        index
        for index, (arm_key, _) in enumerate(ranked_arms, 1)
        if arm_key == ARM
    ][0]
    rank_total = len(ranked_arms)

    def _cmp_line(label: str, key: str) -> str:
        row = comparisons.get(key)
        if not row:
            return f"{label}=NA"
        return (
            f"{label} R@10={row['R@10']:.6f} "
            f"(candidate delta {row['delta_R@10_pp']:+.3f}pp)"
        )

    comparison_line = "; ".join(
        [
            _cmp_line("v3", V3_KEY),
            _cmp_line("v41", V41_KEY),
            _cmp_line("v111", "TIGER_2018_motifgraphsid_v111_hyperbolic_rq"),
            _cmp_line("beh_rq", BEH_KEY),
            _cmp_line("base_rq", BASE_KEY),
        ]
    )
    verdict_word = "accepted" if not verdict["rejected"] else "rejected"
    payload = {
        "schema": "genrec.motifgraphsid.stage3_result/122",
        "status": "finished",
        "variant": ARM,
        "arm": ARM,
        "implementation": (
            "MotifGraphSID v122 preserves the v3 main next-item ranking objective unchanged: "
            "full-catalog Euclidean CE (v3 exact unmasked), valid-catalog stop-gradient self-"
            "excluded Lorentz prototype CE, plus one fixed unit-weight forward-KL hyperbolic "
            "reverse-consensus term whose teacher is an attention-weighted geometric mean "
            "(log-opinion pool) of live per-view Lorentz prototype distributions. The Euclidean "
            "reverse-consensus branch is absent. Per-view teacher distributions over self-"
            "excluded valid support P=9885 use LIVE view directions against DETACHED fused "
            "prototypes with the anchor self column masked; detached normalized attention "
            "weights w_{i,v} combine per-view log probabilities as sum_v w_{i,v} log p_{i,v}, "
            "followed by self-excluded normalization. The live fused-anchor Lorentz student "
            "reuses the live stop-gradient prototype CE logits against the same detached "
            "prototypes and self mask, and the divergence is forward KL(p_teacher || p_student). "
            "Consistency gradients reach live view projections and live fused anchor rows only; "
            "attention weights and prototype rows receive zero consistency gradient. No labels "
            "in reverse consensus, no confidence weighting, mixture weight search, extra "
            "support/cross terms, or parameter tuning; pure-Huber RQ-VAE readout (w=0.05, "
            "delta=1), Euclidean quantization, L1/L2 argmin, L3 Sinkhorn, and raw unit fused "
            "target export are unchanged; hyperbolic geometry enters only next-item ranking."
        ),
        "mechanism_diagnosis": {
            "target_build": {
                "target_path": str(TARGET_PATH),
                "target_sha256": target_stats["target_sha256"],
                "content_digest": target_stats["content_digest"],
                "coverage": target_stats["coverage"],
                "builder_stats_path": str(TARGET_STATS),
                "builder_stats_sha256": sha256(TARGET_STATS),
                "events": int(builder_stats["fusion"]["events"]),
                "catalog_size": int(builder_stats["fusion"]["catalog"]),
                "prototype_catalog": int(builder_stats["fusion"]["prototype_catalog"]),
                "reverse_consensus_consistency": bool(builder_stats["fusion"]["reverse_consensus_consistency"]),
                "reverse_consensus_consistency_weight": float(builder_stats["fusion"]["reverse_consensus_consistency_weight"]),
                "reverse_consensus_consistency_space": builder_stats["fusion"]["reverse_consensus_consistency_space"],
                "reverse_consensus_consistency_teacher_aggregation": builder_stats["fusion"]["reverse_consensus_consistency_teacher_aggregation"],
                "reverse_consensus_consistency_geometry": builder_stats["fusion"]["reverse_consensus_consistency_geometry"],
                "reverse_consensus_consistency_support": builder_stats["fusion"]["reverse_consensus_consistency_support"],
                "stop_gradient_prototypes": bool(builder_stats["fusion"]["stop_gradient_prototypes"]),
                "attention_weighted_live_view_geometric_mean_hyperbolic_reverse_consensus": bool(builder_stats["fusion"]["attention_weighted_live_view_geometric_mean_hyperbolic_reverse_consensus"]),
                "attention_weighted_live_view_reverse_kl_hyperbolic_reverse_consensus": bool(builder_stats["fusion"]["attention_weighted_live_view_reverse_kl_hyperbolic_reverse_consensus"]),
                "reverse_consensus_hyperbolic_geometric_mean_log_opinion_pool": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_geometric_mean_log_opinion_pool"]),
                "reverse_consensus_hyperbolic_reverse_kl": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_reverse_kl"]),
                "live_view_uniform_probability_mean_hyperbolic_reverse_consensus": bool(builder_stats["fusion"]["live_view_uniform_probability_mean_hyperbolic_reverse_consensus"]),
                "reverse_consensus_hyperbolic_uniform_probability_mean": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_uniform_probability_mean"]),
                "reverse_consensus_hyperbolic_logit_consensus": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_logit_consensus"]),
                "reverse_consensus_hyperbolic_per_view_kl": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_per_view_kl"]),
                "reverse_consensus_consistency_branch_weight_sum": None,
                "reverse_consensus_euclidean_branch": bool(builder_stats["fusion"]["reverse_consensus_euclidean_branch"]),
                "reverse_consensus_hyperbolic_branch": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_branch"]),
                "reverse_consensus_hyperbolic_weight": float(builder_stats["fusion"]["reverse_consensus_hyperbolic_weight"]),
                "reverse_consensus_hyperbolic_live_prototype": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_live_prototype"]),
                "reverse_consensus_hyperbolic_symmetric_kl": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_symmetric_kl"]),
                "reverse_consensus_hyperbolic_teacher_views_detached": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_teacher_views_detached"]),
                "reverse_consensus_hyperbolic_teacher_views_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_teacher_views_gradient"]),
                "reverse_consensus_hyperbolic_teacher_attention_detached": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_teacher_attention_detached"]),
                "reverse_consensus_hyperbolic_teacher_attention_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_teacher_attention_gradient"]),
                "reverse_consensus_hyperbolic_teacher_detached": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_teacher_detached"]),
                "reverse_consensus_hyperbolic_prototype_stop_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_prototype_stop_gradient"]),
                "reverse_consensus_hyperbolic_reused_prototype_logits": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_reused_prototype_logits"]),
                "reverse_consensus_hyperbolic_view_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_view_gradient"]),
                "reverse_consensus_hyperbolic_attention_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_attention_gradient"]),
                "reverse_consensus_hyperbolic_anchor_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_anchor_gradient"]),
                "reverse_consensus_hyperbolic_prototype_gradient": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_prototype_gradient"]),
                "reverse_consensus_hyperbolic_self_exclusion": bool(builder_stats["fusion"]["reverse_consensus_hyperbolic_self_exclusion"]),
                "protected_v3_main_unchanged": bool(builder_stats["fusion"]["protected_v3_main_unchanged"]),
                "self_exclusion_euclidean": bool(builder_stats["fusion"]["self_exclusion_euclidean"]),
                "self_exclusion_prototype": bool(builder_stats["fusion"]["self_exclusion_prototype"]),
                "prototype_weight": float(builder_stats["fusion"]["prototype_weight"]),
                "fusion_epochs": int(builder_stats["fusion"]["epochs"]),
                "initial_loss": float(builder_stats["fusion"]["initial_loss"]),
                "final_loss": float(builder_stats["fusion"]["final_loss"]),
                "training_top1": float(builder_stats["fusion"]["training_top1"]),
                "training_top5": float(builder_stats["fusion"]["training_top5"]),
                "training_top10": float(builder_stats["fusion"]["training_top10"]),
                "outer_validation_top1": float(builder_stats["fusion"]["outer_validation_top1"]),
                "outer_validation_top5": float(builder_stats["fusion"]["outer_validation_top5"]),
                "outer_validation_top10": float(builder_stats["fusion"]["outer_validation_top10"]),
                "coordinates": builder_stats["coordinates"],
                "transform": "raw unit fused tangent coordinates; no exp/log/tangent target projection",
                "hypothesis_check": (
                    "v122 kept the v111 live-view teacher directions, detached fused "
                    "prototypes, self-excluded P=9885 support, detached normalized attention "
                    "weights, fixed unit weight 1.0, directed forward KL(p||q) and v3 main "
                    "objective unchanged, changing only teacher view aggregation from "
                    "attention-weighted arithmetic probability mean to attention-weighted "
                    "geometric mean / log-opinion pool (sum_v w_{i,v} log p_{i,v} followed by "
                    "self-excluded normalization). Target geometry effrank "
                    f"{builder_stats['coordinates']['effective_rank']:.3f}, mean pairwise cos "
                    f"{builder_stats['coordinates']['mean_pairwise_cos']:.6f}, top1 variance "
                    f"{builder_stats['coordinates']['top1_variance_fraction']:.6f} (v3 "
                    f"{stage4_v3['target_geometry']['baseline_geometry']['effective_rank']:.3f}/"
                    f"{stage4_v3['target_geometry']['baseline_geometry']['mean_pairwise_cos']:.6f}, "
                    f"v41 {stage4_v41['target_geometry']['baseline_geometry']['effective_rank']:.3f}/"
                    f"{stage4_v41['target_geometry']['baseline_geometry']['mean_pairwise_cos']:.6f}); "
                    "outer-validation top1/top5/top10 "
                    f"{builder_stats['fusion']['outer_validation_top1']:.6f}/"
                    f"{builder_stats['fusion']['outer_validation_top5']:.6f}/"
                    f"{builder_stats['fusion']['outer_validation_top10']:.6f}; neighbor "
                    f"overlap@10 {stage4_v3['target_geometry']['neighbor_overlap_at_10_vs_baseline']:.6f} "
                    f"vs v3 and {stage4_v41['target_geometry']['neighbor_overlap_at_10_vs_baseline']:.6f} "
                    f"vs v41. Stage4 validation vs v3: {stage4_v3_text}; versus v41: "
                    f"{stage4_v41_text}. Formal Stage3 R@10 reached {metrics['test_R@10']:.6f} "
                    f"(full hits {layer['full']}), R@5 {metrics['test_R@5']:.6f}, NDCG@5 "
                    f"{metrics['test_NDCG@5']:.6f}, NDCG@10 {metrics['test_NDCG@10']:.6f}, "
                    f"rank {rank_index} of {rank_total} deterministic ordering; "
                    f"{comparison_line}. The geometric-mean log-opinion-pool mechanism is "
                    f"{verdict_word} relative to the v3 acceptance baseline."
                ),
            },
            "stage2": {
                "sid_quality": sid_quality,
                "occupancy": summary["occupancy"],
                "stage2_metrics": {
                    k: metrics_record.get(k)
                    for k in (
                        "entropy_bits", "conditional_g3_bits", "l3_refinement_gain_bits",
                        "l1_hard_er", "l1_positive_hit_rate", "l1_negative_hit_probability",
                        "l1_distinct", "distinct_l2_prefixes", "distinct_l3_triples",
                        "l1_collision", "l2_collision", "l3_collision",
                        "max_bucket_by_level", "codebook_occupancy",
                    )
                },
                "stage3_layer_hit_decomposition_vs_v41_and_v3": decomposition,
                "sid_partition_vs_references": sid_partition,
            },
        },
        "stage4_diagnostics": {
            "vs_prev_best_v41": stage4_v41,
            "vs_v3": stage4_v3,
        },
        "stage3_protocol": {
            "arm": ARM, "world_size": 4, "train_batch_per_process": 1024,
            "global_train_batch": 4096, "infer_batch_per_process": 1024,
            "epochs": 150, "seed": 42, "beam_size": 20,
            "deterministic": bool(status.get("deterministic", True)),
            "compile": bool(final.get("stage3_input_config", {}).get("compile", False)),
            "fast": bool(final.get("stage3_input_config", {}).get("fast", False)),
            "count_only": bool(final.get("stage3_count_only", True)),
            "completed_epochs": int(final["stage3_completed_epochs"]),
            "final_test_executed": True,
        },
        "stage3_run": {
            "test_final": str(TEST_FINAL),
            "test_final_sha256": sha256(TEST_FINAL),
            "log": str(HG_LOG),
            "log_sha256": sha256(HG_LOG),
            "metrics_stream": str(METRICS_STREAM),
            "checkpoint": final["best_checkpoint"],
            "checkpoint_sha256": final["stage3_checkpoint_sha256"],
            "n_eval": n_eval,
            "metrics": metrics,
            "layer_hits": layer,
            "wall_time_s": wall_time_s,
        },
        "stage2_provenance": {
            "run_id": RUN_ID,
            "result_item_sids": str(SID),
            "sid_sha256": SID_SHA,
            "l3_collision": metrics_record["l3_collision"],
            "l1_collision": metrics_record["l1_collision"],
            "l2_collision": metrics_record["l2_collision"],
            "l1_distinct": metrics_record["l1_distinct"],
            "distinct_l2_prefixes": metrics_record["distinct_l2_prefixes"],
            "distinct_l3_triples": metrics_record["distinct_l3_triples"],
            "codebook_occupancy": metrics_record["codebook_occupancy"],
            "stage2_metrics_record": str(METRICS_RECORD),
            "stage2_source_digest": workspace["source_digest"],
            "stage2_git_commit": receipt["git_commit"],
            "stage2_dynamics": metrics_record["stage2_dynamics"],
            "target": {
                "path": str(TARGET_PATH),
                "sha256": target_stats["target_sha256"],
                "digest": target_stats["content_digest"],
                "coverage": target_stats["coverage"],
                "base_target_sha256": "5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3",
            },
        },
        "comparisons": comparisons,
        "verdict": verdict,
        "notes": (
            f"v122 attention-weighted geometric-mean (log-opinion-pool) hyperbolic reverse "
            f"consensus completed formal Stage2/Stage3 and is {verdict_word}: "
            f"Stage3 R@10={metrics['test_R@10']:.6f}, R@5={metrics['test_R@5']:.6f}, "
            f"NDCG@5={metrics['test_NDCG@5']:.6f}, NDCG@10={metrics['test_NDCG@10']:.6f}, "
            f"full hits {layer['full']}, rank {rank_index} of {rank_total} deterministic "
            f"ordering; {comparison_line}. Target geometry effective rank "
            f"{builder_stats['coordinates']['effective_rank']:.3f} (v41 "
            f"{stage4_v41['target_geometry']['baseline_geometry']['effective_rank']:.3f} / "
            f"v3 {stage4_v3['target_geometry']['baseline_geometry']['effective_rank']:.3f}), "
            f"mean cosine {builder_stats['coordinates']['mean_pairwise_cos']:.6f}, top1 "
            f"variance {builder_stats['coordinates']['top1_variance_fraction']:.6f}, neighbor "
            f"overlap@10 {stage4_v41['target_geometry']['neighbor_overlap_at_10_vs_baseline']:.6f} "
            f"vs v41 and {stage4_v3['target_geometry']['neighbor_overlap_at_10_vs_baseline']:.6f} "
            f"vs v3; validation paired vs v3: {stage4_v3_text}; vs v41: {stage4_v41_text}. "
            f"Stage2 SID sha256 {SID_SHA[:8]}...; verdict and comparisons recorded from "
            "persisted artifacts."
        ),
        "read_stage3_scores": True,
        "recorded_at": "2026-12-20",
    }
    out = HERE / "STAGE3_RESULT_v122_hyperbolic.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
    print("sha256", sha256(out))
    print(json.dumps({
        "metrics": metrics,
        "layer_hits": layer,
        "wall_time_s": wall_time_s,
        "verdict": verdict,
        "stage4_v41_sha": stage4_v41["bundle_sha256"],
        "stage4_v3_sha": stage4_v3["bundle_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
