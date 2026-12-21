#!/usr/bin/env python3
"""Build RQ2 continuous-supervision per-sample hits, comparisons, and report."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
from scipy.stats import binomtest

from tools.research import rq2_relation_feature_interaction as RFI
from tools.research import rq2_relation_preference as RP

ROOT = REPO / "results/research/rq2_continuous"
PER_SAMPLE = ROOT / "per_sample"
DIAG_ROOT = ROOT / "stage3_predictions"
OLD_TIGER_RESULTS = REPO / "results/research/rq2_full_pipeline/rq2_full_results.json"
OLD_TIGER_PER_SAMPLE = (
    REPO / "results/research/rq2_full_pipeline/per_sample/tiger_top10_hits.npz"
)
FORMAL_ROOT = REPO / "results/stage3_T5Train"
SID_ROOT = REPO / "results/stage2_RQ-VAE/_runs"

GROUPS = {
    "tiger": {
        "label": "TIGER（无结构监督，历史参照）",
        "short": "TIGER",
        "variant": "TIGER_2018_base_rq",
        "legacy_tiger": True,
    },
    "full_graph": {
        "label": "完整共购图（连续监督）",
        "short": "Full",
        "variant": "TIGER_2018_motifgraphsid_G_full_rq",
        "sid_sha256": "0ffca231021d867823a2b6f40e2febbdefb7a27ca80bb5ab409681e9249e131a",
        "stage2_run_id": "stage2_f4bc743b22dd4df49ac395aecfeb7f7a",
        "arm": "TIGER_2018_motifgraphsid_G_full_rq",
    },
    "p4": {
        "label": "四节点链 P4（连续监督）",
        "short": "P4",
        "variant": "TIGER_2018_motifgraphsid_G_p4_rq",
        "sid_sha256": "9824d5f9a64a2c7ba4b2b8fe069f26d8874cdcd9f93c3f27686865e9805f39a7",
        "stage2_run_id": "stage2_1131f438fe5d4588bd1b13e7307bbc3a",
        "arm": "TIGER_2018_motifgraphsid_G_p4_rq",
    },
    "k13": {
        "label": "三叶星形 K1,3（连续监督）",
        "short": "K1,3",
        "variant": "TIGER_2018_motifgraphsid_G_k13_rq",
        "sid_sha256": "a7d464cf9354cc1eef6059573a1a5f449256e7488bcdea2cfaedd51773b3ec63",
        "stage2_run_id": "stage2_df8bc58407814a6390748891eed47724",
        "arm": "TIGER_2018_motifgraphsid_G_k13_rq",
    },
    "c4": {
        "label": "无弦四环 C4（连续监督）",
        "short": "C4",
        "variant": "TIGER_2018_motifgraphsid_G_c4_rq",
        "sid_sha256": "5676c2bb91c6bab2bb8bb6135754502367fef6324cd82991b6acfbc405ca0b6c",
        "stage2_run_id": "stage2_4aee96989d5c47c59b3668366dcef048",
        "arm": "TIGER_2018_motifgraphsid_G_c4_rq",
    },
    "uniform_fusion": {
        "label": "多模体均匀融合（连续监督）",
        "short": "Unif",
        "variant": "TIGER_2018_motifgraphsid_G_uniform_rq",
        "sid_sha256": "7a67459e16696e500bc3df5911ffaaf65889e48d555199b07095a4cb772d6fb0",
        "stage2_run_id": "stage2_c7889d2dfb8e4acaa1d516b7d193e05e",
        "arm": "TIGER_2018_motifgraphsid_G_uniform_rq",
    },
    "task_fusion": {
        "label": "多模体连续监督融合 G（任务导向 attention）",
        "short": "G",
        "variant": "TIGER_2018_motifgraphsid_G_continuous_rq",
        "sid_sha256": "f76f28a1dec90c437a20d9571f85ff646cefb1387992cd56051ee818bc48eed9",
        "stage2_run_id": "stage2_e8b5b2de56f14a52b1138600eca93fb7",
        "arm": "TIGER_2018_motifgraphsid_G_continuous_rq",
    },
}
ORDER = (
    "tiger",
    "full_graph",
    "p4",
    "k13",
    "c4",
    "uniform_fusion",
    "task_fusion",
)
SINGLE = ("p4", "k13", "c4")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_file(folder: Path, name: str) -> Path:
    matches = sorted(folder.glob("*/" + name))
    if not matches:
        raise FileNotFoundError(f"no {name} under {folder}")
    return matches[-1]


def formal_for(group: str) -> dict:
    cfg = GROUPS[group]
    if cfg.get("legacy_tiger"):
        old = json.loads(OLD_TIGER_RESULTS.read_text(encoding="utf-8"))
        item = old["groups"]["tiger"]["formal"]
        return {
            "test_final": item["test_final"],
            "test_final_sha256": item.get("test_final_sha256"),
            "metrics": {
                "R@5": float(item["metrics"].get("R@5", item["metrics"].get("test_recall@5"))),
                "R@10": float(item["metrics"].get("R@10", item["metrics"].get("test_recall@10"))),
                "NDCG@5": float(item["metrics"].get("NDCG@5", item["metrics"].get("test_ndcg@5"))),
                "NDCG@10": float(item["metrics"].get("NDCG@10", item["metrics"].get("test_ndcg@10"))),
            },
            "n_eval": int(item.get("n_eval", 24772)),
            "layer_hits": item.get("layer_hits"),
            "sid_sha256": item.get("sid_sha256"),
            "legacy": True,
            "token_layout": {
                "vocab_size": 808,
                "eos_token_id": 807,
                "note": "legacy TIGER baseline; historical reference only",
            },
        }
    variant = cfg["variant"]
    tf = latest_file(
        FORMAL_ROOT / variant / "logs/Amazon_2018_Instruments",
        "test_final.json",
    )
    data = json.loads(tf.read_text(encoding="utf-8"))
    layout = data.get("stage3_input_config", {})
    return {
        "test_final": str(tf),
        "test_final_sha256": sha256_file(tf),
        "metrics": {
            "R@5": float(data["test_recall@5"]),
            "R@10": float(data["test_recall@10"]),
            "NDCG@5": float(data["test_ndcg@5"]),
            "NDCG@10": float(data["test_ndcg@10"]),
        },
        "n_eval": int(data["n_eval"]),
        "layer_hits": data.get("layer_hits"),
        "sid_sha256": data.get("sid_sha256"),
        "stage2_run_id": data.get("stage2_run_id"),
        "stage3_checkpoint_sha256": data.get("stage3_checkpoint_sha256"),
        "stage3_completed_epochs": data.get("stage3_completed_epochs"),
        "stage3_count_only": data.get("stage3_count_only"),
        "stage3_world_size": data.get("stage3_world_size"),
        "stage3_trainer_sha256": data.get("stage3_trainer_sha256"),
        "token_layout": {
            "vocab_size": layout.get("vocab_size"),
            "eos_token_id": layout.get("eos_token_id"),
        },
    }


def parse_prediction_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            rank = item.get("target_rank")
            rows.append(
                (
                    int(item["global_row"]),
                    int(item["target_item"]),
                    -1 if rank is None else int(rank),
                )
            )
    rows.sort(key=lambda row: row[0])
    global_row = np.asarray([row[0] for row in rows], dtype=np.int64)
    target_item = np.asarray([row[1] for row in rows], dtype=np.int64)
    ranks = np.asarray([row[2] for row in rows], dtype=np.int32)
    if not np.array_equal(global_row, np.arange(len(rows), dtype=np.int64)):
        raise ValueError(f"non-contiguous global_row in {path}")
    hit10 = (ranks >= 0) & (ranks < 10)
    return global_row, target_item, hit10, ranks


def prepare_per_sample() -> dict:
    PER_SAMPLE.mkdir(parents=True, exist_ok=True)
    test_targets = (
        __import__("pandas").read_parquet(
            REPO / "results/stage0_build_parquet_2018/test.parquet",
            columns=["target"],
        )["target"]
        .astype(np.int64)
        .to_numpy()
    )
    summary = {}
    for group in ORDER:
        cfg = GROUPS[group]
        out = PER_SAMPLE / f"{group}_top10_hits.npz"
        if cfg.get("legacy_tiger"):
            source = OLD_TIGER_PER_SAMPLE
            with np.load(source, allow_pickle=False) as data:
                global_row = np.asarray(data["global_row"], dtype=np.int64)
                target_item = np.asarray(data["target_item"], dtype=np.int64)
                hit10 = np.asarray(data["hit_top10"], dtype=bool)
                ranks = np.asarray(data["target_rank"], dtype=np.int32)
            source_text = str(source)
        else:
            variant = cfg["variant"]
            pred = latest_file(
                DIAG_ROOT / variant / "logs/Amazon_2018_Instruments",
                "predictions/rank0.jsonl",
            )
            global_row, target_item, hit10, ranks = parse_prediction_file(pred)
            source_text = str(pred)
        if len(global_row) != len(test_targets):
            raise ValueError(f"per-sample length mismatch for {group}")
        if not np.array_equal(target_item, test_targets):
            raise ValueError(f"per-sample target order mismatch for {group}")
        if not out.is_file():
            np.savez_compressed(
                out,
                global_row=global_row,
                target_item=target_item,
                hit_top10=hit10,
                target_rank=ranks,
            )
        else:
            with np.load(out, allow_pickle=False) as data:
                if not np.array_equal(np.asarray(data["hit_top10"], dtype=bool), hit10):
                    raise ValueError(f"existing per-sample file disagrees for {group}")
        summary[group] = {
            "source": source_text,
            "per_sample": str(out),
            "hit_top10": int(hit10.sum()),
            "n": int(len(hit10)),
        }
    return summary


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    discordant = a_only + b_only
    p = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "a_only": a_only,
        "b_only": b_only,
        "delta_pp": float(100.0 * (a.mean() - b.mean())),
        "mcnemar_exact_p": p,
    }


def build_official(formal: dict, per_sample: dict) -> dict:
    groups = {}
    for group in ORDER:
        groups[group] = {
            "label": GROUPS[group]["label"],
            "variant": GROUPS[group]["variant"],
            "formal": formal[group],
            "diagnostic_predictions": {
                "predicted_hit_at_10": per_sample[group]["hit_top10"],
                "source": per_sample[group]["source"],
            },
        }
    return {
        "schema": "genrec.rq2_continuous.official_results/1",
        "dataset": "Amazon_2018_Instruments",
        "seed": 42,
        "n_test_events": 24772,
        "groups": groups,
    }


def run_relation_analysis(official_path: Path) -> dict:
    out = ROOT / "relation_feature_interaction"
    out.mkdir(parents=True, exist_ok=True)
    RFI.OUT_DIR = out
    RFI.LOGS_DIR = out / "logs"
    RFI.ISSUE_DIR = out / "issue"
    RFI.PER_SAMPLE_DIR = PER_SAMPLE
    RFI.OFFICIAL_RESULTS_PATH = official_path
    RFI.MODEL_LABELS = {g: GROUPS[g]["label"] for g in ORDER}
    RFI.MODEL_ORDER = ORDER
    RP.PER_SAMPLE_DIR = PER_SAMPLE
    return RFI.run_analysis()


def summarize(formal: dict, per_sample: dict, relation: dict) -> dict:
    hits = {}
    for group in ORDER:
        with np.load(PER_SAMPLE / f"{group}_top10_hits.npz", allow_pickle=False) as data:
            hits[group] = np.asarray(data["hit_top10"], dtype=bool)
    union_all = np.logical_or.reduce([hits[g] for g in ORDER])
    unique_only = {}
    for group in ORDER:
        others = np.logical_or.reduce([hits[g] for g in ORDER if g != group])
        unique_only[group] = int(np.sum(hits[group] & ~others))
    single_union = np.logical_or.reduce([hits[g] for g in SINGLE])
    single_inter = np.logical_and.reduce([hits[g] for g in SINGLE])
    best_single = max(SINGLE, key=lambda g: float(hits[g].mean()))
    comparisons = {}
    pairs = [
        ("task_fusion", "uniform_fusion"),
        ("task_fusion", "full_graph"),
        ("task_fusion", "p4"),
        ("task_fusion", "k13"),
        ("task_fusion", "c4"),
        ("task_fusion", best_single),
        ("uniform_fusion", "full_graph"),
        ("full_graph", "p4"),
        ("full_graph", "k13"),
        ("full_graph", "c4"),
        ("full_graph", best_single),
        ("p4", "k13"),
        ("p4", "c4"),
        ("k13", "c4"),
    ]
    seen = set()
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        if key in seen:
            continue
        seen.add(key)
        comparisons[key] = mcnemar(hits[a], hits[b])
    table_feature = {}
    for feature, payload in relation["table1_group_recalls"].items():
        groups = payload["groups"]
        table_feature[feature] = {}
        for motif in SINGLE:
            vals = [
                float(info["model_recall10"][motif])
                for info in groups.values()
                if not info.get("low_support")
            ]
            solves = [
                float(info["model_recall10"][motif])
                for info in groups.values()
                if not info.get("low_support")
            ]
            if not solves:
                table_feature[feature][motif] = None
                continue
            max_group = max(
                (
                    (label, float(info["model_recall10"][motif]))
                    for label, info in groups.items()
                    if not info.get("low_support")
                ),
                key=lambda pair: pair[1],
            )
            min_group = min(
                (
                    (label, float(info["model_recall10"][motif]))
                    for label, info in groups.items()
                    if not info.get("low_support")
                ),
                key=lambda pair: pair[1],
            )
            table_feature[feature][motif] = {
                "range_pp": float(100.0 * (max(vals) - min(vals))),
                "max_group": max_group[0],
                "max_recall10": max_group[1],
                "min_group": min_group[0],
                "min_recall10": min_group[1],
                "n_groups": len(vals),
            }
    interaction = {}
    for item in relation["main_interaction_tests"]:
        key = f"{item['feature']}::{item['pair_name']}"
        interaction[key] = {
            "range_pp": item["primary"].get("range_pp"),
            "raw_p": item["primary"].get("raw_p"),
            "holm_p": item.get("holm_p"),
            "estimable": item["primary"].get("estimable"),
        }
    group_rows = {}
    for group in ORDER:
        group_rows[group] = {
            "label": GROUPS[group]["label"],
            "variant": GROUPS[group]["variant"],
            "formal": formal[group],
            "per_sample": per_sample[group],
            "unique_only_vs_other_6": unique_only[group],
        }
    return {
        "schema": "genrec.rq2_continuous.results/1",
        "dataset": "Amazon_2018_Instruments",
        "seed": 42,
        "protocol": {
            "target_generation": "Stage2 MCP deterministic continuous JSD similarity supervision, 3087 support items, 6500 updates",
            "sid_training": "Stage3 MCP 4-card, 1000 epochs, seed 42",
            "t5_training": "Stage4 MCP 150 epochs, beam 20, deterministic count-only",
            "unified_token_layout": {
                "semantic_vocab_size": 788,
                "base_user_token": 789,
                "eos_token_id": 790,
                "vocab_size": 791,
            },
        },
        "groups": group_rows,
        "experiment1": {
            "n_test_events": 24772,
            "union_hits_all_7": int(union_all.sum()),
            "single_motif_union_hits": int(single_union.sum()),
            "single_motif_intersection_hits": int(single_inter.sum()),
            "best_single_arm": best_single,
            "comparisons": comparisons,
        },
        "experiment2": {
            "relation_feature_results": "results/research/rq2_continuous/relation_feature_interaction/results.json",
            "feature_group_recall10_span": table_feature,
            "main_interaction_tests": interaction,
        },
        "relation_analysis_elapsed_s": relation.get("elapsed_s"),
    }


def write_report(result: dict) -> None:
    lines = []
    lines.append("# RQ2：不同局部连接模式的结构监督价值与融合机制（连续预测关联监督重跑）")
    lines.append("")
    lines.append("本报告重跑 RQ2 实验一/二：五组新增实验均使用 Stage2 MCP 生成确定性连续监督 target（训练集 next-item 分布 JSD 相似度的全对 Pearson 相关监督，3087 个 support 商品，6500 次更新），Stage3 MCP 完成 4 卡 1000 epoch seed 42 SID 训练，Stage4 MCP 完成 150 epoch / beam 20 / 确定性 T5 训练。G 组在相同统一词表布局下重跑；TIGER 无结构监督行保留历史参照并单独标明协议差异。")
    lines.append("")
    lines.append("统一 Stage4 token layout：`semantic_vocab_size=788, base_user_token=789, eos=790, vocab_size=791`。")
    lines.append("")
    lines.append("## 实验一：不同局部连接模式的结构监督价值")
    lines.append("")
    lines.append("| 结构监督方式 | R@5 | R@10 | N@5 | N@10 | Top-10 hits | 相对其余6组独有命中 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for group in ORDER:
        row = result["groups"][group]
        m = row["formal"]["metrics"]
        lines.append(
            f"| {row['label']} | {m['R@5']:.6f} | {m['R@10']:.6f} | "
            f"{m['NDCG@5']:.6f} | {m['NDCG@10']:.6f} | "
            f"{row['per_sample']['hit_top10']} | {row['unique_only_vs_other_6']} |"
        )
    e1 = result["experiment1"]
    lines.append("")
    lines.append(
        f"三单模体并集命中 {e1['single_motif_union_hits']}，三者交集 {e1['single_motif_intersection_hits']}，"
        f"七组总并集 {e1['union_hits_all_7']}；最佳单模体为 `{e1['best_single_arm']}`。"
    )
    for key in (
        "task_fusion_vs_uniform_fusion",
        "task_fusion_vs_full_graph",
        "task_fusion_vs_best_single",
        "uniform_fusion_vs_full_graph",
        "full_graph_vs_p4",
        "full_graph_vs_k13",
        "full_graph_vs_c4",
    ):
        if key in e1["comparisons"]:
            c = e1["comparisons"][key]
            lines.append(
                f"- `{key}`: delta={c['delta_pp']:+.4f}pp, "
                f"McNemar p={c['mcnemar_exact_p']:.4g}."
            )
    lines.append("")
    lines.append("`TIGER` 为历史无结构监督参照（旧 T5 token layout `vocab=808/eos=807`），"
                 "只作为背景列示，不参与新统一词表协议的严格同配置比较；五组新实验与 G 均使用相同统一词表。")
    lines.append("")
    lines.append("## 实验二：不同局部连接模式与购买关系特征的联系")
    lines.append("")
    lines.append("复用既有 `rq2_relation_feature_interaction` 分析程序，在相同 24,772 个测试事件和八个训练集特征上重新统计新 per-sample Top-10 命中。下表单元格为该特征各支持关系组之间的 Recall@10 跨度（百分点，最大组/最小组）；完整分组 Recall 表、交互 Wald 检验、固定目标控制与案例在 `relation_feature_interaction/results.json`。")
    lines.append("")
    lines.append("| 购买关系特征 | 四节点链 P4 | 三叶星形 K1,3 | 无弦四环 C4 |")
    lines.append("|---|---:|---:|---:|")
    for feature, values in result["experiment2"]["feature_group_recall10_span"].items():
        cells = []
        for motif in SINGLE:
            item = values.get(motif)
            cells.append(
                "—" if item is None
                else f"{item['range_pp']:.2f} ({item['max_group']}/{item['min_group']})"
            )
        lines.append(f"| {feature} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### 模体对交互检验摘要")
    lines.append("")
    lines.append("| 特征 | 模体对 | 组间范围 (pp) | 未校正 p | Holm p |")
    lines.append("|---|---|---:|---:|---:|")
    for key, item in result["experiment2"]["main_interaction_tests"].items():
        feature, pair = key.split("::", 1)
        lines.append(
            f"| {feature} | {pair} | {item['range_pp']:.4f} | "
            f"{item['raw_p']:.4g} | {item['holm_p']:.4g} |"
        )
    lines.append("")
    lines.append("## 复现与证据")
    lines.append("")
    lines.append("- 目标: `results/research/motifgraphsid/stage5_targets/rq2_G_{full,p4,k13,c4,uniform}/`")
    lines.append("- SID 指标: `results/stage2_RQ-VAE/<arm>/stage2_metrics/`")
    lines.append("- T5 正式: `results/stage3_T5Train/<arm>/logs/Amazon_2018_Instruments/`")
    lines.append("- 逐样本命中: `results/research/rq2_continuous/per_sample/`")
    lines.append("- 关系特征完整结果: `results/research/rq2_continuous/relation_feature_interaction/results.json`")
    lines.append("- 机器可读汇总: `results/research/rq2_continuous/results.json`")
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_supplement(relation: dict) -> None:
    lines = [
        "# RQ2 连续监督重跑：购买关系特征分组完整表",
        "",
        "每行是训练集阈值定义的购买关系特征分组；Recall@10 为组内 Top-10 命中均值，"
        "差值为单模体相对完整共购图的百分点差。完整交互检验见 "
        "`relation_feature_interaction/results.json`。",
        "",
        "| 特征 | 组 | n | " + " | ".join(GROUPS[g]["short"] for g in ORDER)
        + " | P4−Full | K1,3−Full | C4−Full |",
        "|---|---|---:|" + "---:|" * len(ORDER) + "---:|---:|---:|",
    ]
    for feature, payload in relation["table1_group_recalls"].items():
        for group_name, info in payload["groups"].items():
            cells = [f"{float(info['model_recall10'][g]):.5f}" for g in ORDER]
            deltas = [
                f"{float(info['single_motif_delta_vs_full_graph_pp'][m]):+.3f}"
                for m in SINGLE
            ]
            lines.append(
                f"| {feature} | {group_name} | {int(info['n'])} | "
                + " | ".join(cells)
                + " | "
                + " | ".join(deltas)
                + " |"
            )
    lines.append("")
    lines.append("## 主交互检验（特征 × 单模体对）")
    lines.append("")
    lines.append("| 特征 | 模体对 | 组间范围 (pp) | raw p | Holm p |")
    lines.append("|---|---|---:|---:|---:|")
    for item in relation["main_interaction_tests"]:
        lines.append(
            f"| {item['feature']} | {item['pair_name']} | "
            f"{float(item['primary'].get('range_pp') or 0.0):.4f} | "
            f"{float(item['primary'].get('raw_p') or 1.0):.4g} | "
            f"{float(item.get('holm_p') if item.get('holm_p') is not None else 1.0):.4g} |"
        )
    (ROOT / "SUPPLEMENT_TABLES.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    formal = {group: formal_for(group) for group in ORDER}
    per_sample = prepare_per_sample()
    official = build_official(formal, per_sample)
    official_path = ROOT / "official_results.json"
    official_path.write_text(
        json.dumps(official, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.prepare_only:
        print(json.dumps(per_sample, indent=2, ensure_ascii=False))
        return
    relation = run_relation_analysis(official_path)
    result = summarize(formal, per_sample, relation)
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(result)
    write_supplement(relation)
    print(json.dumps({
        "root": str(ROOT),
        "groups": {g: result["groups"][g]["formal"]["metrics"] for g in ORDER},
        "relation_elapsed_s": relation.get("elapsed_s"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
