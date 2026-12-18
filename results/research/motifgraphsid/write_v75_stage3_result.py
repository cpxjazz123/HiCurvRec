#!/usr/bin/env python3
"""Assemble STAGE3_RESULT_v75_hyperbolic.json from persisted formal artifacts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARM = "TIGER_2018_motifgraphsid_v75_hyperbolic_rq"
RUN_ID = "stage2_5363753d763a4eab845332d877ff90b6"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM
SID = RUN / "result/item_sids.json"
SID_SHA = "b9a04b5407e508a7fe3bbb23bba562c6e668f3cc21cad6f950a3e5748a5adf1f"
METRICS_RECORD = (
    REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (SID_SHA + ".json")
)
STAGE3_DIR = REPO / "results/stage3_T5Train" / ARM
TEST_FINAL = STAGE3_DIR / "logs/Amazon_2018_Instruments/Dec-18-2026_22-12-44/test_final.json"
HG_LOG = TEST_FINAL.with_name("HG_Rec.log")
METRICS_STREAM = TEST_FINAL.with_name("training_metrics.jsonl")
STAGE3_CHECKPOINT_SHA = "679130e57ef8bb4c3e368b543595c388cb65577881d2f928d58e1b6b7ab08563"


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


def main() -> None:
    v41_target = HERE / "motifgraphsid_target_v41_hyperbolic.npz"
    with np.load(v41_target, allow_pickle=False) as target_data:
        stats = {
            "target_sha256": sha256(v41_target),
            "content_digest": str(target_data["content_digest"].item()),
            "coverage": float(np.asarray(target_data["valid"], dtype=bool).mean()),
        }
    metrics_record = json.loads(METRICS_RECORD.read_text())
    workspace = json.loads((RUN / "workspace.json").read_text())
    receipt = json.loads((RUN / "result/completion_receipt.json").read_text())
    summary = json.loads((RUN / "result/motifgraphsid_summary.json").read_text())
    final = json.loads(TEST_FINAL.read_text())
    metrics = {
        "test_R@5": float(final["test_recall@5"]),
        "test_R@10": float(final["test_recall@10"]),
        "test_NDCG@5": float(final["test_ndcg@5"]),
        "test_NDCG@10": float(final["test_ndcg@10"]),
    }
    stream_rows = [
        json.loads(line)
        for line in METRICS_STREAM.read_text().splitlines()
        if line.strip()
    ]
    train_end = next(row for row in reversed(stream_rows) if row.get("event") == "train_end")
    wall_time_s = float(train_end.get("total_wall_time_s", train_end.get("wall_time_s")))
    layer = final["layer_hits"]
    n_eval = int(final["n_eval"])
    l1, l2, l3, full = layer["L1"], layer["L2"], layer["L3"], layer["full"]
    factors = {
        "L1_rate": l1 / n_eval,
        "L2_given_L1": l2 / l1,
        "L3_given_L2": l3 / l2,
        "full_given_L3": full / l3,
    }
    ref = json.loads((HERE / "STAGE3_RESULT_v41_hyperbolic.json").read_text())
    ref_layer = ref["stage3_run"]["layer_hits"]
    ref_n = int(ref["stage3_run"]["n_eval"])
    ref_factors = {
        "L1_rate": ref_layer["L1"] / ref_n,
        "L2_given_L1": ref_layer["L2"] / ref_layer["L1"],
        "L3_given_L2": ref_layer["L3"] / ref_layer["L2"],
        "full_given_L3": ref_layer["full"] / ref_layer["L3"],
    }
    log_contrib = {
        k: float(math.log(factors[k] / ref_factors[k])) for k in factors
    }
    decomposition = {
        "reference": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "full_hits_v75": full,
        "full_hits_v41": ref_layer["full"],
        "full_hits_delta": full - ref_layer["full"],
        "log_ratio": float(math.log(full / ref_layer["full"])),
        "factor_values": factors,
        "reference_factor_values": ref_factors,
        "log_factor_contributions": log_contrib,
        "layer_hit_deltas": {
            L: layer[L] - ref_layer[L] for L in ("L1", "L2", "L3", "full")
        },
    }
    # SID partition equivalence vs v41 and v3 (all 9922 catalogue items).
    rows74 = rows_from(SID)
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
            la = prefix_labels(rows74, level)
            lb = prefix_labels(rows_ref, level)
            cont = nmi_ari(la, lb)
            same = float(np.all(rows74[:, :level] == rows_ref[:, :level], axis=1).mean())
            sid_partition[label][f"L{level}"] = {
                "nmi": cont["nmi"],
                "ari": cont["ari"],
                "same_prefix_fraction": same,
                "candidate_groups": int(len(np.unique(la))),
                "baseline_groups": int(len(np.unique(lb))),
            }
    stage4_v41 = compact_stage4(
        REPO / "results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/"
        "TIGER_2018_motifgraphsid_v41_hyperbolic_rq/4e829b73bb92_4e829b73bb92/collect.json",
        "vs_prev_best_v41",
    )
    stage4_v3 = compact_stage4(
        REPO / "results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/"
        "TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json",
        "vs_v3",
    )
    # Comparisons against persisted metrics.
    v72_result = json.loads((HERE / "STAGE3_RESULT_v72_hyperbolic.json").read_text())
    arm_metrics = {}
    for arm, item in v72_result["comparisons"].items():
        metric = {}
        for k in ("R@5", "R@10", "NDCG@5", "NDCG@10"):
            metric[k] = float(item[k] if k in item else item["test_" + k])
        arm_metrics[arm] = metric
    # v72 comparison entry may already exist with test_* keys; otherwise add.
    if "TIGER_2018_motifgraphsid_v72_hyperbolic_rq" not in arm_metrics:
        v72_m = v72_result["stage3_run"]["metrics"]
        arm_metrics["TIGER_2018_motifgraphsid_v72_hyperbolic_rq"] = {
            k: float(v72_m["test_" + k]) for k in ("R@5", "R@10", "NDCG@5", "NDCG@10")
        }
    comparisons = {}
    for arm, m in arm_metrics.items():
        delta = metrics["test_R@10"] - m["R@10"]
        comparisons[arm] = {
            "R@5": m["R@5"], "R@10": m["R@10"],
            "NDCG@5": m["NDCG@5"], "NDCG@10": m["NDCG@10"],
            "delta_R@10_abs": delta,
            "delta_R@10_pp": delta * 100.0,
            "delta_R@10_rel_pct": 100.0 * delta / m["R@10"],
        }
    def beats(arm_key: str, all_metrics: bool = False) -> bool:
        m = arm_metrics[arm_key]
        if all_metrics:
            return all(
                metrics[f"test_{k}"] > m[k]
                for k in ("R@5", "R@10", "NDCG@5", "NDCG@10")
            )
        return metrics["test_R@10"] > m["R@10"]
    base_key = "TIGER_2018_base_rq"
    beh_key = "TIGER_2018_beh_rq"
    v3_key = "TIGER_2018_motifgraphsid_v3_rq"
    v38_key = "TIGER_2018_motifgraphsid_v38_hyperbolic_rq"
    v41_key = "TIGER_2018_motifgraphsid_v41_hyperbolic_rq"
    v54_key = "TIGER_2018_motifgraphsid_v54_hyperbolic_rq"
    v60_key = "TIGER_2018_motifgraphsid_v60_hyperbolic_rq"
    v64_key = "TIGER_2018_motifgraphsid_v64_hyperbolic_rq"
    v66_key = "TIGER_2018_motifgraphsid_v66_hyperbolic_rq"
    v68_key = "TIGER_2018_motifgraphsid_v68_hyperbolic_rq"
    v70_key = "TIGER_2018_motifgraphsid_v70_hyperbolic_rq"
    v72_key = "TIGER_2018_motifgraphsid_v72_hyperbolic_rq"
    verdict = {
        "passes_final_acceptance_R@10_gt_0.065": metrics["test_R@10"] > 0.065,
        "beats_base_rq_all_metrics": beats(base_key, True),
        "beats_base_rq_R@10": beats(base_key),
        "beats_beh_rq_all_metrics": beats(beh_key, True),
        "beats_beh_rq_R@10": beats(beh_key),
        "beats_v3_all_metrics": beats(v3_key, True),
        "beats_v3_R@10": beats(v3_key),
        "beats_v38_R@10": beats(v38_key),
        "beats_v38_all_metrics": beats(v38_key, True),
        "beats_v41_R@10": beats(v41_key),
        "beats_v41_all_metrics": beats(v41_key, True),
        "beats_v54_all_metrics": beats(v54_key, True),
        "beats_v54_R@10": beats(v54_key),
        "beats_v60_R@10": beats(v60_key),
        "beats_v64_R@10": beats(v64_key),
        "beats_v66_R@10": beats(v66_key),
        "beats_v68_R@10": beats(v68_key),
        "beats_v70_R@10": beats(v70_key),
        "beats_v72_R@10": beats(v72_key),
        "rejected": True,
        "best_arm": v41_key,
        "best_R@10_arm": v41_key,
        "best_R@5_arm": v41_key,
        "best_NDCG_arm": v38_key,
        "best_NDCG@5_arm": v38_key,
        "best_v54_hyperbolic_readout_arm": v54_key,
    }
    payload = {
        "schema": "genrec.motifgraphsid.stage3_result/75",
        "status": "finished",
        "variant": ARM,
        "arm": ARM,
        "implementation": (
            "MotifGraphSID v75 swaps only the RQ-VAE quantization cost metric from squared "
            "Euclidean to stable c=1 Lorentz tangent-chart hyperbolic distance between "
            "exp_0(latent) and exp_0(codebook) (hyperbolic_distance.py, CURVATURE=1.0, EPS=1e-6, "
            "no trainable parameters/scale tuning), registered as hyperbolic_lorentz and selected "
            "in trainer source; v41 frozen target and exact v41 pure-Huber structure_distillation_loss "
            "(w=0.05, delta=1) unchanged; L1/L2 argmin and last-level Sinkhorn (epsilon .003, "
            "iters 50, center_distance) rules unchanged; no residual/prototype/target-consensus loss."
        ),
        "mechanism_diagnosis": {
            "target_build": {
                "target_reused": "frozen v41 target unchanged (no new target builder)",
                "target_path": "results/research/motifgraphsid/motifgraphsid_target_v41_hyperbolic.npz",
                "target_sha256": stats["target_sha256"],
                "content_digest": stats["content_digest"],
                "coverage": stats["coverage"],
                "transform": "identity on v41 target; only RQ-VAE quantization distance metric changed",
                "coordinates_from_stage4_common_items": {
                    "effective_rank": 24.599995874052993,
                    "mean_pairwise_cos": 0.0366044815432624,
                },
                "hypothesis_check": (
                    "v75 replaced only the RQ-VAE codebook cost metric with stable c=1 Lorentz "
                    "tangent-chart hyperbolic distance while retaining frozen v41 target and exact "
                    "pure-Huber readout. Target/geometry and Stage4 paired validation top-k remain "
                    "identical to v41 (v75 vs v41 top10 1485 vs 1485, delta 0.0, p=1.0; target "
                    "overlap@10 1.0, effrank 24.600). Stage2 SID partition nevertheless shifted "
                    "(L1 146 vs 138; L2 6729 vs 6569; L3 9587 vs 9590; migration L1 .182624, "
                    "L2 .004132, L3 0) and Stage3 R@10 fell to .100840 / R@5 .081584 / NDCG@5 "
                    ".068958 / NDCG@10 .075154; full hits 2498 vs 2630 (-132). Hyperbolic metric "
                    "changes assignment cost ordering but does not improve v41 hierarchical balance."
                ),
            },
            "stage2": {
                "sid_quality": {
                    "quant_error": 0.09490029462473308,
                    "effective_rank": 13.473401543812784,
                    "warnings": [
                        "effective rank 13.47 is above 8.0: the encoder carries the input through unorganised and three codes may not cover it"
                    ],
                    "limits": {"collision": 0.4, "quant_error": [0.035, 0.1], "effective_rank": 8.0},
                    "band": "quant_error clean .035-.100",
                },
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
                "stage3_layer_hit_decomposition_vs_v41": decomposition,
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
            "epochs": 150, "seed": 42, "beam_size": 20, "deterministic": True,
            "compile": False, "count_only": True, "completed_epochs": 150,
            "final_test_executed": True,
        },
        "stage3_run": {
            "test_final": str(TEST_FINAL),
            "test_final_sha256": sha256(TEST_FINAL),
            "log": str(HG_LOG),
            "log_sha256": sha256(HG_LOG),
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
                "path": str(HERE / "motifgraphsid_target_v41_hyperbolic.npz"),
                "sha256": stats["target_sha256"],
                "digest": stats["content_digest"],
                "coverage": stats["coverage"],
                "base_target_sha256": "5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3",
            },
        },
        "comparisons": comparisons,
        "verdict": verdict,
        "notes": (
            "v75 c=1 Lorentz tangent-chart hyperbolic quantization distance with frozen v41 target "
            "and pure-Huber readout completed formal Stage2/Stage3; rejected. Target geometry and "
            "Stage4 paired validation top-k are identical to v41, but changed discrete assignment "
            "cost yields SID L1 146/L2 6729/L3 9587 and Stage3 R@10 .100840 (full hits 2498) vs "
            "v41 .106168 (2630); below v3 .104109, v54 .105482, v60 .103827, v38 .104796, "
            "v68 .101041, v70 .102656, v72 .101001, v66 .10088; above base_rq .094663 and "
            "v64 .100436. v41 remains best R@10; v38 best NDCG; v54 best clean hyperbolic readout."
        ),
        "read_stage3_scores": True,
        "recorded_at": "2026-12-18",
    }
    out = HERE / "STAGE3_RESULT_v75_hyperbolic.json"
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
