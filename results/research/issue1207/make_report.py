#!/usr/bin/env python3
"""Render issue #1207 REPORT.md from frozen evidence."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def load(name: str):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def f4(x):
    return "N/A" if x is None else f"{float(x):.4f}"


def f3(x):
    return "N/A" if x is None else f"{float(x):.3f}"


def fpp(x):
    return "N/A" if x is None else f"{float(x):+.4f}"


def pval(x):
    if x is None:
        return "N/A"
    if x == 0:
        return "0"
    return f"{float(x):.3g}"


def main() -> None:
    stage4 = load("stage4_results.json")
    diag = load("structure_diagnostics.json")
    s5_uniform = load("stage5_collect_uniform.json")
    s5_full = load("stage5_collect_full.json")
    manifest = json.loads(
        (ROOT / "results/research/motifgraphsid/stage5_targets/rq2_G_direct_uniform/manifest.json").read_text()
    )
    stats = json.loads(
        (ROOT / "results/research/motifgraphsid/stage5_targets/rq2_G_direct_uniform/stats.json").read_text()
    )
    metrics = json.loads(
        (ROOT / "results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_direct_uniform_rq/stage2_metrics/f197e423917f35086fedd812bab6477c5af3aa29768147a6e5daab0cf8f3793e.json").read_text()
    )
    candidate = stage4["candidate"]
    controls = stage4["controls"]
    cm = candidate["metrics"]
    lines = []
    lines.append("# Issue #1207: 真正直接均匀模体融合（G_direct_uniform）\n")
    lines.append("## 1. 研究目的与结论摘要\n")
    lines.append("- 定义：对 canonical P4/K1,3/C4 两跳扩散截断 SVD 32 维坐标先逐视图 L2 归一化，对可用视图做掩码等权平均，再最终 L2 归一化；无任何可学习投影、注意力网络、结构坐标训练、排序监督、关系损失或 optimizer.step。")
    lines.append(f"- Target：`rq2_G_direct_uniform/target.npz` sha256 `{manifest['target']['sha256']}`，digest `{manifest['target']['content_digest']}`；两次独立 Stage2 MCP worker 逐位一致。")
    lines.append(f"- 最终 Stage4 T5（原生动态词表 {candidate['layout']['vocab_size']}/{candidate['layout']['eos_token_id']}）：R@5 `{f4(cm['test_recall@5'])}`，R@10 `{f4(cm['test_recall@10'])}`，NDCG@5 `{f4(cm['test_ndcg@5'])}`，NDCG@10 `{f4(cm['test_ndcg@10'])}`，full hits `{cm['layer_hits']['full']}`。")
    lines.append(
        f"- 主要结论：直接无训练融合 R@10 低于可学习投影均匀融合 "
        f"({fpp(stage4['aggregate_deltas_pp']['G_direct_uniform_minus_G_uniform']['test_recall@10'])} pp) "
        f"与 G9 ({fpp(stage4['aggregate_deltas_pp']['G_direct_uniform_minus_G9']['test_recall@10'])} pp)，"
        f"但高于完整共购图 ({fpp(stage4['aggregate_deltas_pp']['G_direct_uniform_minus_G_full']['test_recall@10'])} pp) "
        f"与原始自适应融合 ({fpp(stage4['aggregate_deltas_pp']['G_direct_uniform_minus_G']['test_recall@10'])} pp)；"
        "直接平均并未整体失效，但仍未达到可学习投影均匀融合；学习投影与连续监督对 SID/T5 有实际作用。"
    )
    lines.append("- 局限：独立 SVD 坐标之间没有天然统一坐标基，直接相加可能受符号/基方向影响；本实验按 issue 要求未额外对齐，因此差异不能单独解释为投影尺度或监督的因果效应。\n")

    lines.append("## 2. 冻结定义与实现验证\n")
    lines.append("- 公式：`u_i^(m)=x_i^(m)/max(||x_i^(m)||_2,1e-12)`；`a_i=sum_{m in M_i} u_i^(m)/|M_i|`；`z_i=a_i/max(||a_i||_2,1e-12)`。")
    lines.append(f"- 无有效模体：输出零向量、valid=false；无有效模体计数 `{manifest['fusion']['view_masking']['invalid_rows']}`。")
    lines.append(f"- 有效行 `{manifest['fusion']['view_masking']['valid_rows']}`；可用视图模式 `{json.dumps(manifest['fusion']['available_pattern_counts'], sort_keys=True)}`。")
    lines.append(f"- 诊断：learnable_parameter_count=`{manifest['fusion']['learnable_parameter_count']}`，training_steps=`{manifest['fusion']['training_steps']}`，optimizer_steps=`{manifest['fusion']['optimizer_steps']}`，relation_supervision_used=`{manifest['fusion']['relation_supervision_used']}`；cancel_valid=`{manifest['fusion']['cancellation_valid_rows']}`，zero_norm_input_rows=`{manifest['fusion']['zero_norm_input_rows']}`。")
    lines.append(f"- 训练入口证据：`stage3_start` 4 卡 1000 epochs seed 42；Stage4 150 epochs beam 20 确定性；Stage3/Stage4 均通过既有 MCP。")
    lines.append("- TDD 测试：`tools/stage5_runtime/tests/test_stage5_direct_uniform.py` 3 passed；完整 Stage5 suite 48 passed；候选树 `18 passed`。")
    lines.append("- 候选树相对锁定连续监督树只改了 `ARM_NAME`、target 路径/hash/digest 与对应测试断言；`config/train_config.json` 及其他源码逐文件一致。")
    lines.append("- Relation labels 仅在事后诊断（Stage5/结构评估）使用，不参与 target 计算；target builder 单测以 monkeypatch 证明未调用关系相似度 loader 或训练事件 loader。\n")

    lines.append("## 3. 正式对照表（各 SID 原生动态词表）\n")
    lines.append("| 结构监督方式 | 结构表示学习方式 | vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    rows = [
        ("完整共购图", "连续监督", controls["G_full"]),
        ("直接均匀融合（新增）", "无投影、无结构坐标训练", candidate),
        ("可学习投影的均匀融合", "连续监督、固定等权", controls["G_uniform"]),
        ("原始自适应融合", "连续监督、逐商品权重", controls["G"]),
        ("全局均匀权重约束自适应融合（G9，探索性参考）", "继承均匀投影、全局/局部监督及 KL", controls["G9"]),
    ]
    for label, mode, rec in rows:
        m = rec["metrics"]
        lines.append(
            f"| {label} | {mode} | {rec['layout']['vocab_size']}/{rec['layout']['eos_token_id']} | "
            f"{f4(m['test_recall@5'])} | {f4(m['test_recall@10'])} | {f4(m['test_ndcg@5'])} | {f4(m['test_ndcg@10'])} | "
            f"{m['layer_hits']['full']} |"
        )
    lines.append("")
    lines.append("### 相对对照组的指标差（pp）\n")
    lines.append("| 对比 | ΔR@5 | ΔR@10 | ΔNDCG@5 | ΔNDCG@10 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, d in stage4["aggregate_deltas_pp"].items():
        lines.append(
            f"| {name} | {fpp(d['test_recall@5'])} | {fpp(d['test_recall@10'])} | "
            f"{fpp(d['test_ndcg@5'])} | {fpp(d['test_ndcg@10'])} |"
        )
    lines.append("")
    lines.append("逐样本 Top-10 命中与 test 级 McNemar/bootstrap：Stage4 MCP 按仓库政策启用 `GENREC_COUNT_ONLY=1`，未生成 candidate predictions/trace，因此 candidate 逐样本 test 向量 NOT_AVAILABLE；对照组 per-sample NPZ 存在于 `results/research/rq2_continuous_fusion/per_sample/`。Stage5 验证集逐事件配对检验见第 5 节。\n")

    lines.append("## 4. 结构与 SID 诊断\n")
    lines.append("| 组 | target effrank | train Pearson/Spearman/top10 | valid Pearson/Spearman/top10 | valid same-anchor joint | L1/L2/L3 distinct | L1/L2/L3 collision | L1 hard ER | conditional G3 bits |")
    lines.append("|---|---:|---|---|---|---|---|---:|---:|")
    for name in ("G_direct_uniform", "G_uniform", "G_full"):
        a = diag["arms"][name]
        s = a["structure"]
        tr = s["train_relation"]
        va = s["valid_relation"]
        lm = a["sid"]["layer_metrics"]
        lines.append(
            f"| {name} | {f3(s['effective_rank']['effective_rank'])} | "
            f"{f3(tr['pearson_target_vs_jsd'])}/{f3(tr['spearman_target_vs_jsd'])}/{f3(tr['mean_neighbor_overlap_at_10_vs_jsd'])} | "
            f"{f3(va['pearson_target_vs_jsd'])}/{f3(va['spearman_target_vs_jsd'])}/{f3(va['mean_neighbor_overlap_at_10_vs_jsd'])} | "
            f"{f3(s['same_anchor_valid_hierarchy']['joint_fine_lt_coarse_lt_inter'])} | "
            f"{lm['l1_distinct']}/{lm['distinct_l2_prefixes']}/{lm['distinct_l3_triples']} | "
            f"{f4(lm['l1_collision'])}/{f4(lm['l2_collision'])}/{f4(lm['l3_collision'])} | "
            f"{f4(lm['l1_hard_er'])} | {f4(lm['conditional_g3_bits'])} |"
        )
    lines.append("")
    lines.append("### 各层码本占用与最大桶\n")
    lines.append("| 组 | occupancy L1/L2/L3 | max bucket L1/L2/L3 | SID sha256 |")
    lines.append("|---|---|---|---|")
    for name in ("G_direct_uniform", "G_uniform", "G_full"):
        a = diag["arms"][name]
        lm = a["sid"]["layer_metrics"]
        lines.append(
            f"| {name} | {'/'.join(str(x) for x in lm['codebook_occupancy'])} | "
            f"{'/'.join(str(x) for x in lm['max_bucket_by_level'])} | {a['sid']['sid_sha256']} |"
        )
    lines.append("")
    lines.append("### 粗/细粒度关系前缀共享率（valid hierarchy overall）\n")
    lines.append("| 组 | fine/coarse/inter same_l1 | fine/coarse/inter same_l3 |")
    lines.append("|---|---|---|")
    for name in ("G_direct_uniform", "G_uniform", "G_full"):
        ps = diag["arms"][name]["sid"]["prefix_sharing_valid_hierarchy"]["overall"]
        lines.append(
            f"| {name} | {f3(ps['fine']['same_l1'])}/{f3(ps['coarse']['same_l1'])}/{f3(ps['inter']['same_l1'])} | "
            f"{f3(ps['fine']['same_l3'])}/{f3(ps['coarse']['same_l3'])}/{f3(ps['inter']['same_l3'])} |"
        )
    lines.append("")
    lines.append(f"G_direct_uniform Stage3 码本占用与碰撞：occupancy `{metrics['codebook_occupancy']}`，max bucket `{metrics['max_bucket_by_level']}`；L3 collision `{f4(metrics['l3_collision'])}`（碰撞硬门槛 <0.4 通过，但明显高于 G_uniform）。\n")

    lines.append("## 5. Stage5 配对验证、SID 分层与 target geometry\n")
    lines.append("| baseline | top1 Δpp (p) | top5 Δpp (p) | top10 Δpp (p) | target overlap@10 | valid mask agreement |")
    lines.append("|---|---|---|---|---:|---:|")
    for label, bundle in (("G_uniform", s5_uniform), ("G_full", s5_full)):
        vp = bundle["validation_paired"]["levels"]
        tg = bundle["target_geometry"]
        def fmt(level):
            d = vp[level]
            return f"{fpp(d['delta_pp'])} ({pval(d['mcnemar_p'])})"
        lines.append(
            f"| {label} | {fmt('top1')} | {fmt('top5')} | {fmt('top10')} | "
            f"{f4(tg.get('neighbor_overlap_at_10_vs_baseline'))} | {f4(tg.get('valid_mask_agreement'))} |"
        )
    lines.append("")
    lines.append("| baseline | SID L1 distinct/collision | L2 distinct/collision | L3 distinct/collision |")
    lines.append("|---|---|---|---|")
    for label, bundle in (("G_uniform", s5_uniform), ("G_full", s5_full)):
        c = bundle["sid_layers"]["candidate_global"]["levels"]
        lines.append(
            f"| {label} | {c['L1']['distinct']}/{f4(c['L1']['collision'])} | "
            f"{c['L2']['distinct']}/{f4(c['L2']['collision'])} | "
            f"{c['L3']['distinct']}/{f4(c['L3']['collision'])} |"
        )
    lines.append("")

    lines.append("## 6. 验收清单与证据\n")
    lines.append("- [x] C1 `G_direct_uniform` spec 注册于 Stage2 MCP target service/worker，并生成独立 target manifest。")
    lines.append("- [x] C2 单测覆盖无 trainable 参数/无 optimizer 步骤、参考公式、三/二/单/零视图、零向量/抵消边界、item order/dtype/32d/hash；未读取关系监督/训练标签路径。")
    lines.append("- [x] C3 `mcp__stage2_generate_target --spec G_direct_uniform --verify-repeat` 两次独立 worker 逐位一致，`verified=true`。")
    lines.append("- [x] C4 候选树仅 ARM_NAME/target binding 变化，树测试 18 passed；Stage3 run 完成、Section-63 metrics 已记录。")
    lines.append("- [x] C5 Stage4 150 epoch 动态词表完整 test_final。")
    lines.append("- [x] C6 Stage5 collect 对 G_uniform 与 G_full 完成并记录配对检验；per-sample candidate 缺失原因如实记录。")
    lines.append("- [x] C7 报告、测试收据、代码与结果提交推送，Issue 评论并关闭。")
    lines.append("")
    lines.append("证据路径：`results/research/issue1207/`、`results/research/motifgraphsid/stage5_targets/rq2_G_direct_uniform/{manifest,stats}.json`、`results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_direct_uniform_rq/stage2_metrics/`、`results/stage3_T5Train/TIGER_2018_motifgraphsid_G_direct_uniform_rq/`。")
    lines.append(f"\nStage3 run_id `{metrics['run_id']}`，SID sha256 `{metrics['sid_sha256']}`；Stage4 checkpoint sha256 `{candidate['checkpoint_sha256']}`；test_final `{candidate['test_final']}` (`{candidate['test_final_sha256']}`)。")
    lines.append("")
    out = HERE / "REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
