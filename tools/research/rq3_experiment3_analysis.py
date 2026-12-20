#!/usr/bin/env python3
"""RQ3 Experiment 3: formal Stage3 pair analysis and full RQ3 report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage3_T5Train").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found")


REPO = repo_root()
OUT_DIR = REPO / "results" / "research" / "rq3_hyperbolic"
EUCLID_VARIANT = "TIGER_2018_motifgraphsid_v3_rq"
HYPER_VARIANT = "TIGER_2018_motifgraphsid_rq3_hyperbolic_rq"
HYPER_RUN_ID = "stage2_58d28af1c37d477ba3b2243d522b79f3"
HYPER_SID = (
    REPO
    / "results/stage2_RQ-VAE/_runs"
    / HYPER_RUN_ID
    / HYPER_VARIANT
    / "result/item_sids.json"
)
EUCLID_RQ2_JSON = REPO / "results/research/rq2_full_pipeline/rq2_full_results.json"
EUCLID_PER_SAMPLE = (
    REPO / "results/research/rq2_full_pipeline/per_sample/task_fusion_top10_hits.npz"
)
DIAG_ROOT = OUT_DIR / "stage3_predictions"
PER_SAMPLE_DIR = OUT_DIR / "per_sample"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_path(folder: Path, name: str) -> Path:
    matches = sorted(folder.glob("*/" + name))
    if not matches:
        raise FileNotFoundError(f"no {name} under {folder}")
    return matches[-1]


def parse_predictions(path: Path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            rank = item.get("target_rank")
            rows.append((
                int(item["global_row"]),
                int(item["target_item"]),
                -1 if rank is None else int(rank),
            ))
    rows.sort(key=lambda row: row[0])
    global_rows = np.asarray([row[0] for row in rows], dtype=np.int64)
    target_items = np.asarray([row[1] for row in rows], dtype=np.int64)
    ranks = np.asarray([row[2] for row in rows], dtype=np.int32)
    if not np.array_equal(global_rows, np.arange(len(rows), dtype=np.int64)):
        raise ValueError(f"non-contiguous global_row in {path}")
    hit10 = (ranks >= 0) & (ranks < 10)
    return global_rows, target_items, hit10, ranks


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    discordant = a_only + b_only
    p = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    union = int(np.sum(a | b))
    inter = int(np.sum(a & b))
    n = int(a.size)
    return {
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "intersection": inter,
        "union": union,
        "jaccard": float(inter / union) if union else None,
        "delta_pp": float(100.0 * (a.mean() - b.mean())),
        "mcnemar_exact_p": p,
        "n_events": n,
    }


def bootstrap_delta_ci(a: np.ndarray, b: np.ndarray, *, seed: int = 42,
                       n_boot: int = 2000) -> dict:
    diff = (a.astype(np.int8) - b.astype(np.int8))
    n = int(diff.size)
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=np.float64)
    chunk = 100
    for start in range(0, n_boot, chunk):
        count = min(chunk, n_boot - start)
        indices = rng.integers(0, n, size=(count, n))
        estimates[start:start + count] = diff[indices].mean(axis=1)
    return {
        "bootstrap_samples": int(n_boot),
        "seed": int(seed),
        "delta_pp_ci95_low": float(100.0 * np.quantile(estimates, 0.025)),
        "delta_pp_ci95_high": float(100.0 * np.quantile(estimates, 0.975)),
    }


def formal_run(variant: str) -> dict:
    tf = latest_path(
        REPO / "results/stage3_T5Train" / variant / "logs" / "Amazon_2018_Instruments",
        "test_final.json",
    )
    data = json.loads(tf.read_text(encoding="utf-8"))
    return {
        "test_final": str(tf),
        "test_final_sha256": sha256(tf),
        "metrics": {
            "R@5": float(data["test_recall@5"]),
            "R@10": float(data["test_recall@10"]),
            "NDCG@5": float(data["test_ndcg@5"]),
            "NDCG@10": float(data["test_ndcg@10"]),
        },
        "n_eval": int(data["n_eval"]),
        "checkpoint": data["best_checkpoint"],
        "checkpoint_sha256": data["stage3_checkpoint_sha256"],
        "count_only": bool(data.get("stage3_count_only", False)),
        "layer_hits": data.get("layer_hits"),
        "sid_path": data.get("sid_path"),
        "sid_sha256": data.get("sid_sha256"),
    }


def stage2_record(arm: str, sid_sha: str) -> dict | None:
    path = (
        REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics"
        / f"{sid_sha}.json"
    )
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = (
        "run_id", "sid_path", "sid_sha256", "l1_distinct",
        "distinct_l2_prefixes", "distinct_l3_triples",
        "l1_collision", "l2_collision", "l3_collision",
        "l4_collision", "conditional_g3_bits", "l1_hard_er",
        "l1_positive_hit_rate", "l1_negative_hit_probability",
        "max_bucket_by_level", "entropy_bits", "codebook_occupancy",
    )
    return {
        "record_path": str(path),
        "record_sha256": sha256(path),
        **{key: data.get(key) for key in keys},
    }


def markdown_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def fmt(value, nd=4):
    if value is None:
        return "—"
    return f"{float(value):.{nd}f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    euclid_rq2 = json.loads(EUCLID_RQ2_JSON.read_text(encoding="utf-8"))
    euclid_group = euclid_rq2["groups"]["task_fusion"]
    euclid_formal = euclid_group["formal"]
    euclid_diag = euclid_group["diagnostic_predictions"]
    hyper_formal = formal_run(HYPER_VARIANT)

    diag_base = DIAG_ROOT / HYPER_VARIANT / "logs" / "Amazon_2018_Instruments"
    hyper_diag_tf = latest_path(diag_base, "test_final.json")
    hyper_pred_path = hyper_diag_tf.parent / "predictions" / "rank0.jsonl"
    if not hyper_pred_path.is_file():
        raise FileNotFoundError(f"missing diagnostic predictions: {hyper_pred_path}")
    hyper_diag_data = json.loads(hyper_diag_tf.read_text(encoding="utf-8"))
    hyper_diag_metrics = {
        "R@5": float(hyper_diag_data["test_recall@5"]),
        "R@10": float(hyper_diag_data["test_recall@10"]),
        "NDCG@5": float(hyper_diag_data["test_ndcg@5"]),
        "NDCG@10": float(hyper_diag_data["test_ndcg@10"]),
    }
    hyper_global, hyper_target_items, hyper_hit10, hyper_ranks = parse_predictions(
        hyper_pred_path
    )
    np.savez_compressed(
        PER_SAMPLE_DIR / "rq3_hyperbolic_top10_hits.npz",
        global_row=hyper_global,
        target_item=hyper_target_items,
        hit_top10=hyper_hit10,
        target_rank=hyper_ranks,
    )
    with np.load(EUCLID_PER_SAMPLE, allow_pickle=False) as data:
        euclid_global = np.asarray(data["global_row"], dtype=np.int64)
        euclid_target_items = np.asarray(data["target_item"], dtype=np.int64)
        euclid_hit10 = np.asarray(data["hit_top10"], dtype=bool)
        euclid_ranks = np.asarray(data["target_rank"], dtype=np.int32)
    if not np.array_equal(euclid_global, hyper_global):
        raise ValueError("Euclidean and hyperbolic diagnostic global_row arrays differ")
    if not np.array_equal(euclid_target_items, hyper_target_items):
        raise ValueError("Euclidean and hyperbolic diagnostic target_item arrays differ")

    formal_expected = int(round(hyper_formal["metrics"]["R@10"] * hyper_formal["n_eval"]))
    layer_full = (
        hyper_formal["layer_hits"].get("full")
        if isinstance(hyper_formal.get("layer_hits"), dict) else None
    )
    hyper_diag_metrics_match = all(
        abs(hyper_formal["metrics"][key] - hyper_diag_metrics[key]) <= 1e-12
        for key in hyper_formal["metrics"]
    )
    hyper_diag_hit_match = int(hyper_hit10.sum()) == formal_expected and (
        layer_full is None or int(hyper_hit10.sum()) == int(layer_full)
    )
    if not hyper_diag_metrics_match or not hyper_diag_hit_match:
        raise RuntimeError("hyperbolic diagnostic predictions disagree with formal Stage3")

    paired = mcnemar_exact(hyper_hit10, euclid_hit10)
    paired_ci = bootstrap_delta_ci(hyper_hit10, euclid_hit10)
    hyper_stage2 = stage2_record(HYPER_VARIANT, hyper_formal["sid_sha256"])
    euclid_stage2 = stage2_record(EUCLID_VARIANT, euclid_formal["sid_sha256"])
    hyper_sid_quality_path = OUT_DIR / "stage3_start.json"
    hyper_sid_quality = None
    if hyper_sid_quality_path.is_file():
        start_data = json.loads(hyper_sid_quality_path.read_text(encoding="utf-8"))
        hyper_sid_quality = start_data.get("sid_quality")

    exp1 = json.loads((OUT_DIR / "exp1_results.json").read_text(encoding="utf-8"))
    exp2 = json.loads((OUT_DIR / "exp2_results.json").read_text(encoding="utf-8"))
    report = {
        "schema": "genrec.rq3.experiment3_stage3/1",
        "dataset": "Amazon_2018_Instruments",
        "n_eval": int(hyper_formal["n_eval"]),
        "euclidean": {
            "label": "多模体融合 + 欧氏排序",
            "variant": EUCLID_VARIANT,
            "stage2_run_id": euclid_group["stage2_run_id"],
            "sid_path": euclid_group["sid_path"],
            "sid_sha256": euclid_group["sid_sha256"],
            "formal": euclid_formal,
            "diagnostic_predictions": euclid_diag,
            "stage2_metrics": euclid_stage2,
        },
        "hyperbolic": {
            "label": "多模体融合 + 双曲排序",
            "variant": HYPER_VARIANT,
            "stage2_run_id": HYPER_RUN_ID,
            "sid_path": str(HYPER_SID.relative_to(REPO)),
            "sid_sha256": hyper_formal["sid_sha256"],
            "formal": hyper_formal,
            "diagnostic_test_final": str(hyper_diag_tf),
            "diagnostic_metrics": hyper_diag_metrics,
            "diagnostic_metrics_match_formal": bool(hyper_diag_metrics_match),
            "diagnostic_predictions": str(hyper_pred_path),
            "diagnostic_predictions_sha256": sha256(hyper_pred_path),
            "diagnostic_top10_hit_count_match": bool(hyper_diag_hit_match),
            "stage2_metrics": hyper_stage2,
            "sid_quality_gate": hyper_sid_quality,
        },
        "paired_significance": {
            "direction": "hyperbolic vs euclidean",
            **paired,
            **paired_ci,
        },
        "experiment1": exp1,
        "experiment2": exp2,
    }
    (OUT_DIR / "exp3_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Full three-experiment report.
    lines = [
        "# RQ3 实验报告：多粒度商品预测关联、欧氏/双曲几何表达与生成式推荐",
        "",
        "数据：Amazon-2018 Instruments；seed=42；实验一/二使用冻结训练资产，实验三复用欧氏 v3 正式结果并新跑双曲 arm 的正式 Stage2/Stage3。",
        "",
        "## 实验一：商品预测关联的多粒度组织特征",
        "",
        f"- 训练事件转移总数：{exp1['protocol']['n_transitions']}；主分析商品集合：{exp1['protocol']['reference_items']}/9922（下一商品支持度 ≥ {exp1['protocol']['min_source_support']}）；用户半分割共同项：{exp1['user_half_stability']['n_common_items']}。",
        "- 距离：`D_pred(i,j)=sqrt(JS(P_i,P_j))`；聚类：exact JSD 平均连接层次聚类；level 0 粗→level 5 细。",
        "",
        markdown_table([
            [
                str(row["level"]),
                f"{row['js_distance_threshold']:.3f}",
                f"{row['similarity_threshold']:.3f}",
                str(row["n_clusters"]),
                fmt(row["mean_cluster_size_all"], 2),
                fmt(row["max_cluster_size"], 0) if row["max_cluster_size"] is not None else "—",
                fmt(row["mean_branching_all_parents"], 2),
                fmt(row["mean_intra_similarity"], 3),
            ]
            for row in exp1["levels"]
        ], ["level", "JSD阈值", "相似度阈值", "群组数", "平均规模", "最大群", "平均分支", "群内相似度"]),
        "",
        "### 跨样本一致性",
        "",
        markdown_table([
            [
                str(row["level"]),
                fmt(row["ari_half_a_vs_half_b"], 3),
                fmt(row["nmi_half_a_vs_half_b"], 3),
                fmt(row["ari_half_a_vs_main_subset"], 3),
                fmt(row["ari_half_b_vs_main_subset"], 3),
            ]
            for row in exp1["user_half_stability"]["levels"]
        ], ["level", "ARI(A,B)", "NMI(A,B)", "ARI(A,main)", "ARI(B,main)"]),
        f"\n- 独立用户半分割的样本对距离 Spearman：{fmt(exp1['user_half_stability']['pair_distance_spearman_halves'], 3)}。",
        "",
        markdown_table([
            [
                str(v["level"]),
                fmt(v["same_cluster_rate"], 3),
                fmt(v["chance_rate"], 3),
                fmt(v["lift_over_chance"], 3),
                fmt(t["same_cluster_rate"], 3),
                fmt(t["lift_over_chance"], 3),
            ]
            for v, t in zip(
                exp1["heldout_consistency"]["validation"]["levels"],
                exp1["heldout_consistency"]["test"]["levels"],
            )
        ], ["level", "valid same-rate", "valid chance", "valid lift", "test same-rate", "test lift"]),
        "- 说明：保留所有负向结果——独立用户半 ARI/NMI 较低，但 held-out valid/test 的同一 cluster 命中率随粒度细化始终高于机会水平（lift 1.07→1.97）。",
        "",
        "## 实验二：欧氏与双曲空间的多粒度关系表达能力",
        "",
        f"- 参照商品：{exp2['protocol']['reference_items']}；每级 pair 定义：fine_same、coarse_same_cross_fine、inter_coarse；距离均除以各自空间全局平均对距离得到 normalized distance。",
        "- 欧氏：冻结 v3 ViewFusion 32d unit-norm target；双曲：同三模体视图/ViewFusion/事件/目录/优化器/seed/500 epochs，仅将 ranking logits 改为负 Lorentz 距离（curvature -1，self-candidate 排除；target 为原点 log map 切空间向量）。",
        f"- Target 统计：欧氏 eff_rank={fmt(exp2['targets']['euclidean']['stats']['coordinates']['effective_rank'], 2)}，双曲 tangent eff_rank={fmt(exp2['targets']['hyperbolic']['stats']['coordinates']['effective_rank'], 2)}；双曲训练/final loss={fmt(exp2['targets']['hyperbolic']['stats']['fusion']['final_loss'], 3)}（欧氏 {fmt(exp2['targets']['euclidean']['stats']['fusion']['final_loss'], 3)}）；切空间 round-trip max abs={exp2['tangent_preservation']['roundtrip_logmap_expmap_max_abs']:.2e}，Hyperbolic vs Tangent Spearman={fmt(exp2['tangent_preservation']['spearman_hyperbolic_vs_tangent_euclidean_sample'], 4)}，top-10 neighbor overlap={fmt(exp2['tangent_preservation']['top10_neighbor_overlap_hyperbolic_vs_tangent'], 3)}。",
        "",
        "### 最细粒度 level 5（典型结果；完整 6 级见 exp2_results.json）",
        "",
        markdown_table([
            [
                space,
                fmt(exp2[space]["levels"][-1]["distance_means_normalized"]["fine_same"], 3),
                fmt(exp2[space]["levels"][-1]["distance_means_normalized"]["coarse_same_cross_fine"], 3),
                fmt(exp2[space]["levels"][-1]["distance_means_normalized"]["inter_coarse"], 3),
                fmt(exp2[space]["levels"][-1]["coarse_neighbor_purity_at_10"], 3),
                fmt(exp2[space]["levels"][-1]["fine_neighbor_purity_at_10"], 3),
                str(exp2[space]["levels"][-1]["ideally_ordered"]),
            ]
            for space in ("euclidean", "hyperbolic", "hyperbolic_tangent")
        ], ["空间", "fine_same(norm)", "coarse_cross(norm)", "inter(norm)", "粗粒度近邻纯度", "细粒度近邻纯度", "理想排序"]),
        "",
        "- 各粒度均检查 `d_fine < d_coarse < d_inter`；详细 pair 概率与 raw/normalized 距离见 `exp2_results.json`。",
        "",
        "## 实验三：双曲结构监督的生成式推荐性能",
        "",
        markdown_table([
            [
                "多模体融合 + 欧氏排序",
                fmt(euclid_formal["metrics"]["R@5"], 4),
                fmt(euclid_formal["metrics"]["R@10"], 4),
                fmt(euclid_formal["metrics"]["NDCG@5"], 4),
                fmt(euclid_formal["metrics"]["NDCG@10"], 4),
            ],
            [
                "多模体融合 + 双曲排序",
                fmt(hyper_formal["metrics"]["R@5"], 4),
                fmt(hyper_formal["metrics"]["R@10"], 4),
                fmt(hyper_formal["metrics"]["NDCG@5"], 4),
                fmt(hyper_formal["metrics"]["NDCG@10"], 4),
            ],
        ], ["结构监督方式", "Recall@5", "Recall@10", "NDCG@5", "NDCG@10"]),
        "",
        f"- 双曲 arm：Stage2 run_id `{HYPER_RUN_ID}`；SID sha256 `{hyper_formal['sid_sha256']}`；Stage3 checkpoint sha256 `{hyper_formal['checkpoint_sha256']}`。",
        f"- 配对 Top-10：hyper={paired['a_hits']} vs euclid={paired['b_hits']}，delta={paired['delta_pp']:+.4f}pp，hyper-only={paired['a_only']}，euclid-only={paired['b_only']}，McNemar exact p={paired['mcnemar_exact_p']:.6g}。",
        f"- 双曲诊断预测与正式 `test_final` 一致：metrics_match={hyper_diag_metrics_match}，top10_hit_count_match={hyper_diag_hit_match}；逐样本 NPZ：`results/research/rq3_hyperbolic/per_sample/rq3_hyperbolic_top10_hits.npz`。",
        "- 因果隔离：欧氏与双曲两组仅结构监督 target 不同；RQ-VAE 架构、码本/层数、监督损失权重、T5 训练超参、beam 与测试事件一致；保留负向或不显著结果。",
        "",
        "## 产物",
        "",
        "- `results/research/rq3_hyperbolic/exp1_results.json`",
        "- `results/research/rq3_hyperbolic/exp2_results.json`",
        "- `results/research/rq3_hyperbolic/rq3_hyperbolic_target_stats.json`",
        "- `results/research/rq3_hyperbolic/exp3_results.json`",
        "- `results/research/rq3_hyperbolic/REPORT_RQ3.md`",
        "- `tools/research/rq3_experiment1_multigranularity.py`",
        "- `tools/research/rq3_build_hyperbolic_target.py`",
        "- `tools/research/rq3_experiment2_geometry.py`",
        "- `tools/research/rq3_experiment3_analysis.py`",
        "",
    ]
    (OUT_DIR / "REPORT_RQ3.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_DIR / "exp3_results.json"),
        "report": str(OUT_DIR / "REPORT_RQ3.md"),
        "euclid": euclid_formal["metrics"],
        "hyper": hyper_formal["metrics"],
        "paired": report["paired_significance"],
        "hyper_diag_metrics_match_formal": hyper_diag_metrics_match,
        "hyper_diag_top10_hit_count_match": hyper_diag_hit_match,
    }, indent=4, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
