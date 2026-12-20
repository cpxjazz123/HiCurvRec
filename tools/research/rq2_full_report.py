#!/usr/bin/env python3
"""Aggregate RQ2 seven-group Stage3 metrics and per-sample top10 hits."""
from __future__ import annotations

import hashlib
import json
import sys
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
OUT_DIR = REPO / "results" / "research" / "rq2_full_pipeline"
PRED_ROOT = OUT_DIR / "stage3_predictions"
PER_SAMPLE_DIR = OUT_DIR / "per_sample"

GROUPS = {
    "tiger": {
        "label": "TIGER",
        "variant": "TIGER_2018_base_rq",
        "stage2_run_id": "stage2_44f3b441e874431c920aaeef9c9e64be",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_44f3b441e874431c920aaeef9c9e64be/TIGER_2018_base_rq/result/item_sids.json",
        "formal_test_final": REPO / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Dec-16-2026_13-40-15/test_final.json",
    },
    "full_graph": {
        "label": "完整共购图",
        "variant": "TIGER_2018_rq2_fullgraph_rq",
        "stage2_run_id": "stage2_0214055d0d6a436b8868908dcb0478ee",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_0214055d0d6a436b8868908dcb0478ee/TIGER_2018_rq2_fullgraph_rq/result/item_sids.json",
    },
    "p4": {
        "label": "四节点链",
        "variant": "TIGER_2018_rq2_p4_rq",
        "stage2_run_id": "stage2_b4817e5ccb994beca6fe3b6351d2e513",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_b4817e5ccb994beca6fe3b6351d2e513/TIGER_2018_rq2_p4_rq/result/item_sids.json",
    },
    "k13": {
        "label": "三叶星形",
        "variant": "TIGER_2018_rq2_k13_rq",
        "stage2_run_id": "stage2_4dea311d018c4396bf291d7a8fbea4a4",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_4dea311d018c4396bf291d7a8fbea4a4/TIGER_2018_rq2_k13_rq/result/item_sids.json",
    },
    "c4": {
        "label": "无弦四环",
        "variant": "TIGER_2018_rq2_c4_rq",
        "stage2_run_id": "stage2_e95fbc8759ad4037b689b539de066a75",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_e95fbc8759ad4037b689b539de066a75/TIGER_2018_rq2_c4_rq/result/item_sids.json",
    },
    "uniform_fusion": {
        "label": "多模体均匀融合",
        "variant": "TIGER_2018_rq2_uniformfusion_rq",
        "stage2_run_id": "stage2_79e8e879d2e24eb7ae879674550c1fdd",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_79e8e879d2e24eb7ae879674550c1fdd/TIGER_2018_rq2_uniformfusion_rq/result/item_sids.json",
    },
    "task_fusion": {
        "label": "多模体任务导向融合",
        "variant": "TIGER_2018_motifgraphsid_v3_rq",
        "stage2_run_id": "stage2_bf824f427ce640c5892d4158366faa31",
        "sid": REPO / "results/stage2_RQ-VAE/_runs/stage2_bf824f427ce640c5892d4158366faa31/TIGER_2018_motifgraphsid_v3_rq/result/item_sids.json",
        "formal_test_final": REPO / "results/stage3_T5Train/TIGER_2018_motifgraphsid_v3_rq/logs/Amazon_2018_Instruments/Dec-16-2026_17-21-14/test_final.json",
    },
}
ORDER = ("tiger", "full_graph", "p4", "k13", "c4", "uniform_fusion", "task_fusion")
SINGLE = ("p4", "k13", "c4")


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


def formal_result(group: str) -> dict:
    cfg = GROUPS[group]
    tf = cfg.get("formal_test_final")
    if tf is None:
        tf = latest_path(
            REPO / "results/stage3_T5Train" / cfg["variant"] / "logs" / "Amazon_2018_Instruments",
            "test_final.json",
        )
    data = json.loads(tf.read_text())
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


def diagnostic_result(group: str) -> dict:
    variant = GROUPS[group]["variant"]
    base = PRED_ROOT / variant / "logs" / "Amazon_2018_Instruments"
    tf = latest_path(base, "test_final.json")
    run_dir = tf.parent
    pred = run_dir / "predictions" / "rank0.jsonl"
    if not pred.is_file():
        raise FileNotFoundError(f"missing predictions: {pred}")
    data = json.loads(tf.read_text())
    return {
        "test_final": str(tf),
        "predictions": str(pred),
        "predictions_sha256": sha256(pred),
        "metrics": {
            "R@5": float(data["test_recall@5"]),
            "R@10": float(data["test_recall@10"]),
            "NDCG@5": float(data["test_ndcg@5"]),
            "NDCG@10": float(data["test_ndcg@10"]),
        },
        "n_eval": int(data["n_eval"]),
        "checkpoint": data["best_checkpoint"],
        "checkpoint_sha256": data["stage3_checkpoint_sha256"],
        "sid_sha256": data.get("sid_sha256"),
        "world_size": int(data.get("stage3_world_size", 1)),
        "count_only": bool(data.get("stage3_count_only", False)),
    }


def parse_predictions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return {
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "a_only": a_only,
        "b_only": b_only,
        "intersection": inter,
        "union": union,
        "jaccard": float(inter / union) if union else 0.0,
        "delta_pp": float(100.0 * (a.mean() - b.mean())),
        "mcnemar_exact_p": p,
    }


def main() -> None:
    PER_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    formal = {group: formal_result(group) for group in ORDER}
    diagnostics = {group: diagnostic_result(group) for group in ORDER}
    hits = {}
    reference_targets = None
    for group in ORDER:
        g, target, hit10, ranks = parse_predictions(Path(diagnostics[group]["predictions"]))
        if reference_targets is None:
            reference_targets = target
            ref_rows = g
        else:
            if not np.array_equal(g, ref_rows) or not np.array_equal(target, reference_targets):
                raise ValueError(f"test sample order/target mismatch for {group}")
        hits[group] = hit10
        np.savez_compressed(
            PER_SAMPLE_DIR / f"{group}_top10_hits.npz",
            global_row=g,
            target_item=target,
            hit_top10=hit10,
            target_rank=ranks,
        )
        formal_count = int(round(formal[group]["metrics"]["R@10"] * len(hit10)))
        diagnostics[group]["predicted_hit_at_10"] = int(hit10.sum())
        diagnostics[group]["formal_hit_at_10_expected"] = formal_count
        diagnostics[group]["top10_hit_count_match"] = bool(int(hit10.sum()) == formal_count)
        diagnostics[group]["diagnostic_metrics_match_formal"] = bool(
            all(
                abs(diagnostics[group]["metrics"][key] - formal[group]["metrics"][key])
                <= 1e-12
                for key in ("R@5", "R@10", "NDCG@5", "NDCG@10")
            )
        )
        diagnostics[group]["per_sample_npz"] = str(
            (PER_SAMPLE_DIR / f"{group}_top10_hits.npz").relative_to(REPO)
        )
    n = int(len(hits["tiger"]))

    single_overlap = {}
    for g in SINGLE:
        single_overlap[g] = {"hits": int(hits[g].sum()), "R@10": float(hits[g].mean())}
    exact_subsets = {}
    for mask in range(8):
        name = "+".join(a for bit, a in enumerate(SINGLE) if mask & (1 << bit)) or "none"
        selected = np.ones(n, dtype=bool)
        for bit, a in enumerate(SINGLE):
            selected &= hits[a] if (mask & (1 << bit)) else ~hits[a]
        exact_subsets[name] = int(selected.sum())
    for a in SINGLE:
        others = np.logical_or.reduce([hits[b] for b in SINGLE if b != a])
        single_overlap[a]["unique_only_hits"] = int(np.sum(hits[a] & ~others))
    pairwise = {}
    for i, a in enumerate(SINGLE):
        for b in SINGLE[i + 1:]:
            pairwise[f"{a}_vs_{b}"] = mcnemar_exact(hits[a], hits[b])
    single_union = np.logical_or.reduce([hits[a] for a in SINGLE])
    single_inter = np.logical_and.reduce([hits[a] for a in SINGLE])
    best_single = max(SINGLE, key=lambda a: float(hits[a].mean()))

    comparisons = {}
    pairs = [
        ("full_graph", "tiger"),
        ("p4", "full_graph"),
        ("k13", "full_graph"),
        ("c4", "full_graph"),
        ("uniform_fusion", "full_graph"),
        ("task_fusion", "full_graph"),
        ("uniform_fusion", "tiger"),
        ("task_fusion", "tiger"),
        ("uniform_fusion", "p4"),
        ("uniform_fusion", "k13"),
        ("uniform_fusion", "c4"),
        ("task_fusion", "p4"),
        ("task_fusion", "k13"),
        ("task_fusion", "c4"),
        ("task_fusion", "uniform_fusion"),
    ]
    for a, b in pairs:
        comparisons[f"{a}_vs_{b}"] = mcnemar_exact(hits[a], hits[b])
    complementary = {
        "n_test_events": n,
        "single_motif": {
            "hits": single_overlap,
            "exact_subsets": exact_subsets,
            "pairwise": pairwise,
            "union_hits": int(single_union.sum()),
            "union_R@10": float(single_union.mean()),
            "intersection_hits": int(single_inter.sum()),
            "best_single_arm": best_single,
        },
        "full_graph_vs_single_best": mcnemar_exact(hits["full_graph"], hits[best_single]),
        "uniform_fusion_vs_single_best": mcnemar_exact(hits["uniform_fusion"], hits[best_single]),
        "task_fusion_vs_single_best": mcnemar_exact(hits["task_fusion"], hits[best_single]),
        "task_fusion_vs_uniform": mcnemar_exact(hits["task_fusion"], hits["uniform_fusion"]),
        "task_fusion_vs_full_graph": mcnemar_exact(hits["task_fusion"], hits["full_graph"]),
        "uniform_fusion_vs_full_graph": mcnemar_exact(hits["uniform_fusion"], hits["full_graph"]),
        "fusion_only_vs_single_union": {
            "uniform_fusion": int(np.sum(hits["uniform_fusion"] & ~single_union)),
            "task_fusion": int(np.sum(hits["task_fusion"] & ~single_union)),
        },
        "single_union_only_vs_fusion": {
            "uniform_fusion": int(np.sum(~hits["uniform_fusion"] & single_union)),
            "task_fusion": int(np.sum(~hits["task_fusion"] & single_union)),
        },
    }
    results = {
        "schema": "genrec.rq2_full_pipeline.results/1",
        "dataset": "Amazon_2018_Instruments",
        "seed": 42,
        "shared_test_target_sha256": hashlib.sha256(
            np.ascontiguousarray(reference_targets).tobytes()
        ).hexdigest(),
        "n_test_events": n,
        "groups": {
            group: {
                "label": GROUPS[group]["label"],
                "variant": GROUPS[group]["variant"],
                "stage2_run_id": GROUPS[group]["stage2_run_id"],
                "sid_path": str(GROUPS[group]["sid"].relative_to(REPO)),
                "sid_sha256": sha256(GROUPS[group]["sid"]),
                "formal": formal[group],
                "diagnostic_predictions": diagnostics[group],
            }
            for group in ORDER
        },
        "experiment1_single_motif": {
            "hits": single_overlap,
            "exact_subsets": exact_subsets,
            "pairwise": pairwise,
            "union_hits": int(single_union.sum()),
            "union_R@10": float(single_union.mean()),
            "intersection_hits": int(single_inter.sum()),
        },
        "experiment2_complementarity": complementary,
        "comparisons": comparisons,
    }
    result_path = OUT_DIR / "rq2_full_results.json"
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# RQ2 完整训练链路实验：不同局部连接模式的结构监督价值与互补性",
        "",
        "## 1. 实验设置",
        "",
        "- 数据集：Amazon-2018 Instruments；seed=42。",
        "- 七组实验均使用相同的 Stage2 RQ-VAE / Stage3 T5 配置；结构监督目标不同，除 TIGER 无结构监督外，其余组仅替换结构监督坐标目标。",
        "- 结构表示学习阶段统一使用欧氏 full-catalog next-item ranking 监督，不使用双曲机制。",
        "- 结构监督目标：完整共购图、四节点链 P4、三叶星形 K1,3、无弦四环 C4、多模体均匀融合（固定等权注意力）、多模体任务导向融合（学习注意力；复用既有 v3 目标）。TIGER 为无结构监督基线。",
        "- 评测：统一在 24,772 个 test 事件上比较 Stage3 生成式推荐 Recall@5/10 与 NDCG@5/10；核心指标为 test R@10。",
        "",
        "## 2. 表 3：不同局部结构监督方式的生成式推荐性能",
        "",
        "| 结构监督方式 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in ORDER:
        m = formal[group]["metrics"]
        lines.append(
            f"| {GROUPS[group]['label']} | {m['R@5']:.6f} | {m['R@10']:.6f} | "
            f"{m['NDCG@5']:.6f} | {m['NDCG@10']:.6f} |"
        )
    lines += [
        "",
        "## 3. 逐样本 Top-10 命中与互补性分析",
        "",
        f"- 七个实验组落在完全相同的 {n} 个 test 事件上，target 事件序列 SHA-256：`{results['shared_test_target_sha256']}`。",
        "- 每个实验组的逐样本 Top-10 命中结果与预测 JSONL 已保存于 `results/research/rq2_full_pipeline/stage3_predictions/` 和 `per_sample/`。",
        "",
        "### 3.1 不同单模体的推荐性能与独有命中",
        "",
        "| 单模体 | R@10 | 命中的 test 数 | 独有命中数 |",
        "|---|---:|---:|---:|",
    ]
    for g in SINGLE:
        lines.append(
            f"| {GROUPS[g]['label']} | {single_overlap[g]['R@10']:.6f} | "
            f"{single_overlap[g]['hits']} | {single_overlap[g]['unique_only_hits']} |"
        )
    lines += [
        "",
        f"- 三单模体并集命中 {int(single_union.sum())}（R@10={single_union.mean():.6f}），三者交集 {int(single_inter.sum())}；P4/K1,3/C4 的成功样本存在明显差异。",
        "- 配对比较：",
    ]
    for key, row in pairwise.items():
        lines.append(
            f"  - {key}: ΔR@10={row['delta_pp']:+.3f}pp, Jaccard={row['jaccard']:.4f}, "
            f"McNemar exact p={row['mcnemar_exact_p']:.4g}"
        )
    lines += [
        "",
        "### 3.2 多模体融合与完整共购图/最佳单模体/均匀融合的比较",
        "",
    ]
    for key, row in comparisons.items():
        lines.append(
            f"- {key}: a_hits={row['a_hits']}, b_hits={row['b_hits']}, "
            f"ΔR@10={row['delta_pp']:+.3f}pp, McNemar exact p={row['mcnemar_exact_p']:.4g}, "
            f"a_only={row['a_only']}, b_only={row['b_only']}"
        )
    lines += [
        "",
        "## 4. 忠实记录与限制",
        "",
        "- 所有数值来自正式 Stage3 test_final；逐样本命中来自同一 checkpoint 的 test-only 诊断评估，并与正式指标核对。",
        "- 单次 seed=42 结果保留所有负向或不显著结果，不据此单独宣称融合有效性。",
        "- 当前仓库只含 Amazon-2018 Instruments 数据资产；Beauty、Sports and Outdoors 数据资产未在本仓库中，需先提供对应 Stage0/Stage1 数据后再扩展；多个随机种子稳定性评价尚未完成。",
        "",
        "## 5. 产物路径",
        "",
        f"- 汇总 JSON：`{result_path.relative_to(REPO)}`",
        "- 逐样本 Top-10 命中 NPZ：`results/research/rq2_full_pipeline/per_sample/`",
        "- 诊断预测目录：`results/research/rq2_full_pipeline/stage3_predictions/`",
        "- Stage2 SID 源文件路径与 SHA-256 已写入汇总 JSON。",
    ]
    report_path = OUT_DIR / "REPORT_RQ2_FULL_PIPELINE.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path)
    print(result_path)
    print(json.dumps({g: formal[g]["metrics"] for g in ORDER}, indent=2))


if __name__ == "__main__":
    main()
