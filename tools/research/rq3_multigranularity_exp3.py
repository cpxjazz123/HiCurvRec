#!/usr/bin/env python3
"""Collect and compare RQ3 Experiment-3 formal Stage3 results for groups A-D."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

REPO = _REPO_ROOT
OUT_DIR = REPO / "results/research/rq3_multigranularity_exp3"
METRIC_KEYS = ("R@5", "R@10", "NDCG@5", "NDCG@10")
TEST_FINAL_METRIC_KEYS = {
    "R@5": "test_recall@5",
    "R@10": "test_recall@10",
    "NDCG@5": "test_ndcg@5",
    "NDCG@10": "test_ndcg@10",
}
COMPARISONS = {
    "C_vs_A": ("C", "A", "C > A: 多粒度关系监督是否改善欧氏表示的推荐价值"),
    "D_vs_B": ("D", "B", "D > B: 多粒度关系监督是否改善双曲表示的推荐价值"),
    "D_vs_C": ("D", "C", "D > C: 相同监督下双曲空间是否具有额外推荐价值"),
    "D_vs_A": ("D", "A", "D > A: 完整多模体双曲+关系监督是否优于原始欧氏方案"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_reuse_decision(
    current_sha: str,
    current_digest: str,
    reference_sha: str,
    reference_digest: str,
) -> dict:
    """Strict reuse gate: target file SHA and content digest must both match."""
    reasons = []
    if current_sha != reference_sha:
        reasons.append(
            f"target sha256 differs ({current_sha} != {reference_sha})"
        )
    if current_digest != reference_digest:
        reasons.append(
            f"target content digest differs ({current_digest} != {reference_digest})"
        )
    if reasons:
        return {"reuse": False, "reason": "; ".join(reasons)}
    return {
        "reuse": True,
        "reason": "target sha256 and content digest are identical",
    }


def build_comparisons(group_results: dict) -> dict:
    comparisons = {}
    for key, (candidate, baseline, direction) in COMPARISONS.items():
        cand_formal = group_results[candidate]["formal"]
        base_formal = group_results[baseline]["formal"]
        n_eval_equal = cand_formal.get("n_eval") == base_formal.get("n_eval")
        metric_rows = {}
        for metric in METRIC_KEYS:
            cand_value = float(cand_formal[metric])
            base_value = float(base_formal[metric])
            metric_rows[metric] = {
                "baseline": base_value,
                "candidate": cand_value,
                "delta_pp": 100.0 * (cand_value - base_value),
                "expected_direction_met": bool(cand_value > base_value),
            }
        comparisons[key] = {
            "name": direction,
            "direction": direction,
            "candidate": candidate,
            "baseline": baseline,
            "n_eval_equal": bool(n_eval_equal),
            "metrics": metric_rows,
        }
    return comparisons


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _fmt_pp(value: float) -> str:
    return f"{float(value):+.4f}"


def build_report_markdown(
    group_results: dict,
    comparisons: dict,
    *,
    reference_audit: dict | None = None,
    manifest: dict | None = None,
) -> str:
    lines = [
        "# RQ3 实验三报告：多粒度结构监督的生成式推荐价值（Instruments）",
        "",
        "数据：Amazon-2018 Instruments；四组 A–D 均使用实验二重新训练得到的固定结构表示目标，"
        "经相同 RQ-VAE 生成 SID、再由冻结 T5 协议完成最终推荐评估。唯一变量为几何空间"
        "（欧氏/双曲）与多粒度关系监督（无/有），RQ-VAE 架构、码本大小、量化层数、结构监督"
        "损失权重、训练配置及 T5 训练配置全部一致。",
        "",
        "## 表 5：不同几何空间与多粒度关系监督下的生成式推荐性能",
        "",
        "| 组 | 结构监督方式 | R@5 | R@10 | N@5 | N@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in ("A", "B", "C", "D"):
        group = group_results[name]
        formal = group["formal"]
        lines.append(
            f"| {name} | {group['label']} | {_fmt(formal['R@5'])} | "
            f"{_fmt(formal['R@10'])} | {_fmt(formal['NDCG@5'])} | "
            f"{_fmt(formal['NDCG@10'])} |"
        )
    lines.extend(["", "**分析（表 5）：**"])
    c_vs_a = comparisons["C_vs_A"]
    d_vs_b = comparisons["D_vs_B"]
    d_vs_c = comparisons["D_vs_C"]
    d_vs_a = comparisons["D_vs_A"]
    lines.append(
        f"- C vs. A：多粒度关系监督使欧氏表示的 R@10 变化 "
        f"{_fmt_pp(c_vs_a['metrics']['R@10']['delta_pp'])}pp，"
        f"R@5 {_fmt_pp(c_vs_a['metrics']['R@5']['delta_pp'])}pp；"
        f"预期方向 C > A {'成立' if c_vs_a['metrics']['R@10']['expected_direction_met'] else '未成立'}。"
    )
    lines.append(
        f"- D vs. B：多粒度关系监督使双曲表示的 R@10 变化 "
        f"{_fmt_pp(d_vs_b['metrics']['R@10']['delta_pp'])}pp，"
        f"R@5 {_fmt_pp(d_vs_b['metrics']['R@5']['delta_pp'])}pp；"
        f"预期方向 D > B {'成立' if d_vs_b['metrics']['R@10']['expected_direction_met'] else '未成立'}。"
    )
    lines.append(
        f"- D vs. C（相同监督下双曲相对欧氏的额外价值）：R@10 差值 "
        f"{_fmt_pp(d_vs_c['metrics']['R@10']['delta_pp'])}pp，"
        f"R@5 差值 {_fmt_pp(d_vs_c['metrics']['R@5']['delta_pp'])}pp；"
        f"预期方向 D > C {'成立' if d_vs_c['metrics']['R@10']['expected_direction_met'] else '未成立'}。"
    )
    lines.append(
        f"- D vs. A：完整多模体双曲+多粒度关系监督相对原始欧氏的 R@10 差值 "
        f"{_fmt_pp(d_vs_a['metrics']['R@10']['delta_pp'])}pp，"
        f"R@5 差值 {_fmt_pp(d_vs_a['metrics']['R@5']['delta_pp'])}pp；"
        f"预期方向 D > A {'成立' if d_vs_a['metrics']['R@10']['expected_direction_met'] else '未成立'}。"
    )
    lines.extend(
        [
            "",
            "## 对照关系与指标差值",
            "",
            "| 对照 | 假设/问题 | R@5 Δ(pp) | R@10 Δ(pp) | N@5 Δ(pp) | N@10 Δ(pp) | 方向是否满足 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for key, row in comparisons.items():
        metrics = row["metrics"]
        met = all(
            metrics[m]["expected_direction_met"] for m in METRIC_KEYS
        )
        lines.append(
            f"| {key} | {row['name']} | "
            f"{_fmt_pp(metrics['R@5']['delta_pp'])} | "
            f"{_fmt_pp(metrics['R@10']['delta_pp'])} | "
            f"{_fmt_pp(metrics['NDCG@5']['delta_pp'])} | "
            f"{_fmt_pp(metrics['NDCG@10']['delta_pp'])} | "
            f"{'满足' if met else '未满足（保留负向/不一致结果）'} |"
        )
    lines.extend(["", "**分析（对照）：**"])
    lines.append(
        "本表保留所有真实结果，不因预期方向调整结论。重点看 D vs. C：在相同多粒度关系监督下，"
        "它独立检验双曲几何是否带来额外推荐收益；同时核对 C vs. A 与 D vs. B 是否说明关系监督"
        "本身的推荐价值，以及 D vs. A 是否说明完整方案相对原始欧氏方案的价值。"
    )
    if reference_audit:
        lines.extend(
            [
                "",
                "## 参考结果一致性核查",
                "",
                "按要求先核查 A/B 已有参考结果是否可直接复用：只有结构监督目标与训练配置完全一致"
                "（目标文件 SHA/digest 一致）时才复用，否则重新训练。核查结果如下：",
                "",
                "| 参考组 | 参考 variant | 是否直接复用 | 核查结论 |",
                "|---|---|---|---|",
            ]
        )
        for key in ("reference_euclidean", "reference_hyperbolic"):
            entry = reference_audit.get(key, {})
            lines.append(
                f"| {key} | {entry.get('variant', '—')} | "
                f"{'是' if entry.get('reuse_directly') else '否'} | "
                f"{entry.get('reason', '—')} |"
            )
        lines.extend(
            [
                "",
                "结论：A/B 参考结果绑定的目标文件与新实验 A/B 目标并非逐字节一致，因此四组 A–D "
                "全部按相同冻结协议重新训练 RQ-VAE 与 T5，避免把目标微小差异或旧双曲配置差异混入对照。",
            ]
        )
    if manifest:
        lines.extend(
            [
                "",
                "## 配置一致性",
                "",
                "- Stage2 源码树：四组均从冻结 MotifGraphSID v3 RQ-VAE 树克隆，只改 ARM_NAME、"
                "目标绑定常量及接线测试身份；RQ-VAE 架构、码本 `(256,256,256)`、坐标维度 32、"
                "seed 42、1000 epochs、4 卡配方、结构监督权重 0.05 与 Huber delta 1.0 完全一致。",
                "- 双曲组 B/D 使用实验二训练得到的原点对数映射切空间向量作为固定结构监督目标；"
                "Stage2 只做固定 readout 目标监督，不在 RQ-VAE 中再次引入双曲几何。",
                "- Stage3 四组均经 `mcp__stage3_start` 走冻结 `stage3_T5Train/train_HG-Rec.py`"
                "（150 epochs、seed 42、beam size 20、严格确定性），仅 SID 输入不同。",
                "- 本报告只关注最终生成式推荐性能；SID 前缀共享率、码本利用率与量化前后关系保留"
                "情况留待 RQ4 分析。",
            ]
        )
    lines.extend(
        [
            "",
            "## 复算与证据",
            "",
            "- 聚合脚本：`tools/research/rq3_multigranularity_exp3.py`",
            "- 结果 JSON：`results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`",
            "- 实验 manifest：`results/research/rq3_multigranularity_exp3/manifest.json`",
            "- 各组 Stage2 metrics 记录位于 `results/stage2_RQ-VAE/<arm>/stage2_metrics/<sid_sha256>.json`（写出于读取 Stage3 成绩之前）",
            "- 本轮所有判断只基于上述持久化 artifact，未修改冻结 Stage3 协议。",
        ]
    )
    return "\n".join(lines) + "\n"


def latest_test_final(variant: str) -> Path:
    root = (
        REPO
        / "results/stage3_T5Train"
        / variant
        / "logs"
        / "Amazon_2018_Instruments"
    )
    matches = sorted(root.glob("*/test_final.json"))
    if not matches:
        raise FileNotFoundError(f"no test_final.json for {variant} under {root}")
    return matches[-1]


def collect_results() -> dict:
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    groups = {}
    for name in ("A", "B", "C", "D"):
        spec = manifest["groups"][name]
        arm = spec["stage2_arm"]
        test_final_path = latest_test_final(arm)
        test_final = json.loads(test_final_path.read_text(encoding="utf-8"))
        sid_sha = str(test_final["sid_sha256"])
        metric_path = (
            REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics"
            / f"{sid_sha}.json"
        )
        if not metric_path.is_file():
            raise FileNotFoundError(f"missing Stage2 metrics record {metric_path}")
        stage2_metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        if stage2_metrics.get("sid_sha256") != sid_sha:
            raise ValueError(f"Stage2 metric SID mismatch for group {name}")
        if stage2_metrics.get("target_digest") != spec["target_digest"]:
            raise ValueError(f"Stage2 target digest mismatch for group {name}")
        formal = {
            **{
                metric: float(test_final[key])
                for metric, key in TEST_FINAL_METRIC_KEYS.items()
            },
            "n_eval": int(test_final["n_eval"]),
            "test_final": str(test_final_path.relative_to(REPO)),
            "test_final_sha256": sha256(test_final_path),
            "stage3_checkpoint": test_final.get("best_checkpoint"),
            "stage3_checkpoint_sha256": test_final.get(
                "stage3_checkpoint_sha256"
            ),
            "stage3_count_only": bool(test_final.get("stage3_count_only", False)),
            "layer_hits": test_final.get("layer_hits"),
        }
        groups[name] = {
            "group": name,
            "label": spec["label"],
            "space": spec["space"],
            "relation_supervision": bool(spec["relation_supervision"]),
            "target_path": spec["target_path"],
            "target_sha256": spec["target_sha256"],
            "target_digest": spec["target_digest"],
            "stage2_arm": arm,
            "stage2_run_id": stage2_metrics["run_id"],
            "sid_sha256": sid_sha,
            "sid_path": stage2_metrics["sid_path"],
            "stage2_metrics_record": str(metric_path.relative_to(REPO)),
            "stage2_metrics_sha256": sha256(metric_path),
            "formal": formal,
        }
    comparisons = build_comparisons(groups)
    reference_audit = manifest.get("reference_consistency_audit", {})
    report = build_report_markdown(
        groups,
        comparisons,
        reference_audit=reference_audit,
        manifest=manifest,
    )
    return {
        "schema": "genrec.rq3.multigranularity_exp3.stage3_results/1",
        "dataset": "Amazon_2018_Instruments",
        "manifest": manifest,
        "groups": groups,
        "comparisons": comparisons,
        "reference_consistency_audit": reference_audit,
        "report_markdown": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", default=True)
    parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = collect_results()
    (OUT_DIR / "STAGE3_RESULTS.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "REPORT_RQ3_EXP3.md").write_text(
        results["report_markdown"], encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(OUT_DIR / "STAGE3_RESULTS.json"),
                "report": str(OUT_DIR / "REPORT_RQ3_EXP3.md"),
                "groups": {
                    name: results["groups"][name]["formal"]
                    for name in ("A", "B", "C", "D")
                },
                "comparisons": {
                    key: {
                        "R@10_delta_pp": value["metrics"]["R@10"]["delta_pp"],
                        "direction_met": value["metrics"]["R@10"]["expected_direction_met"],
                    }
                    for key, value in results["comparisons"].items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
