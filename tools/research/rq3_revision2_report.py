#!/usr/bin/env python3
"""Generate the RQ3 iteration-2 report with one table followed by analysis."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results/research/rq3_revision2"


def load(name):
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def main():
    stats = {}
    for tag in ("R_E", "R_H", "R_E_rms", "R_H_rms"):
        p = OUT_DIR / "targets" / f"{tag}_stats.json"
        if p.is_file():
            stats[tag] = json.loads(p.read_text(encoding="utf-8"))
    p2 = load("p2_geometry_results.json")
    p3 = load("p3_quantization_results.json")
    p4_path = OUT_DIR / "p4_stage3_results.json"
    p4 = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.is_file() else None

    lines = [
        "# RQ3 继续迭代报告（迭代 2）：解耦方向/半径与 RMS 归一化半径",
        "",
        "一张表紧跟一段分析；所有实验均为 Amazon-2018 Instruments、seed=42。",
        "",
        "## 迭代 1 的遗留问题与本次改动",
        "",
        "上一轮 D（单位范数取消）出现范数贴上限（83.0% 商品 >95% 上限）与有效秩坍塌（1.59）。"
        "本次将方向与半径显式解耦：方向来自单位归一化 ViewFusion；半径由共享线性头给出，"
        "并实现两种参数化：`bounded`（sigmoid 压入 [0.25,2.0]）和 `rms_normalized`"
        "（tanh 指数缩放后按全部有效商品 RMS 固定为 1，避免整体尺度成为 logit 温度旋钮）。"
        "欧氏与双曲共享完全相同的方向/半径架构与参数量，仅评分距离不同；"
        "双曲温度在训练批初始 non-self logit std 上与同配置欧氏解耦模型对齐。",
        "",
        "## P1/P2：解耦方向-半径的欧氏/双曲对照",
        "",
        "| 组 | 空间/半径模式 | 温度 τ | 验证集 Top-10 ↑ | 有效秩 | 半径 mean±std | 5% 边界占比 | 半径-支持度 Spearman |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "R_E": "欧氏 / bounded",
        "R_H": "双曲 / bounded",
        "R_E_rms": "欧氏 / RMS 归一化",
        "R_H_rms": "双曲 / RMS 归一化",
    }
    for tag in ("R_E", "R_H", "R_E_rms", "R_H_rms"):
        if tag not in stats:
            continue
        s = stats[tag]
        c = s["coordinates"]
        lines.append(
            f"| {tag} ({labels[tag]}) | {s['geometry']} | {fmt(s['temperature'])} | "
            f"{fmt(s['fusion']['validation_top10'],5)} | {fmt(c['effective_rank'],2)} | "
            f"{fmt(c['norm_mean'],3)}±{fmt(c['norm_std'],3)} | "
            f"{fmt(c['fraction_within_5pct_of_bounds'],3)} | "
            f"{fmt(c['radius_vs_train_support_spearman'],3)} |"
        )
    lines.extend([
        "",
        "**分析：** bounded 两组半径仍高度饱和（R_E 99.4%、R_H 99.8% 落于上限 5% 邻域），"
        "说明仅设范围上限仍会被模型当作全局 logit 缩放旋钮；RMS 归一化成功消除了饱和"
        "（边界占比 0%，半径 std 约 0.17–0.18，学习到的半径与训练支持度相关 Spearman "
        "0.60/0.47），但验证排序显著低于原 A（0.0988），R_E_rms=0.0698、R_H_rms=0.0674，"
        "且同配置欧氏高于双曲。结论：**显式解耦半径确实让表示使用了径向自由度，但当前"
        "排序监督下的径向自由度没有转化为验证排序收益，负曲率也没有优于匹配的欧氏径向对照。**",
        "",
        "## P2：多粒度几何与切空间保持",
        "",
        "| 组 | L5 fine/coarse/inter (norm) | 联合顺序概率 | 粗/细近邻纯度 | 空间-切空间 Spearman | top-10 重合 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for tag in ("R_E", "R_H", "R_E_rms", "R_H_rms"):
        if tag not in p2["results"]:
            continue
        r = p2["results"][tag]
        level = r["geometry_metrics"]["levels"][-1]
        norm = level["distance_means_normalized"]
        lines.append(
            f"| {tag} | {fmt(norm['fine_same'],3)} / "
            f"{fmt(norm['coarse_same_cross_fine'],3)} / {fmt(norm['inter_coarse'],3)} | "
            f"{fmt(level['order_probabilities']['joint_triple_order'],3)} | "
            f"{fmt(level['coarse_neighbor_purity_at_10'],3)} / "
            f"{fmt(level['fine_neighbor_purity_at_10'],3)} | "
            f"{fmt(r['tangent_preservation']['spearman_space_vs_tangent_euclidean'],4)} | "
            f"{fmt(r['tangent_preservation']['top10_neighbor_overlap_space_vs_tangent'],3)} |"
        )
    lines.extend([
        "",
        "**分析：** 四组在全部粒度都满足 `d_fine<d_coarse<d_inter`；RMS 归一化双曲"
        "的切空间保持接近但非完全（Spearman 0.997、top-10 重合 0.925），近邻纯度"
        "低于 bounded 组（0.074/0.045 vs 0.090/0.057），说明固定整体半径缩放后仍有"
        "轻微的径向-角度耦合损失。多粒度排序方向成立不等于邻域保真提升。",
        "",
        "## P3/P4：SID 量化保留与正式 Stage3 推荐性能",
        "",
    ])
    if p4 is not None:
        euc = p4["euclidean"]
        hyp = p4["radial_hyperbolic"]
        paired = p4["paired_significance"]
        lines.extend([
            "| 监督方式 | L1 distinct | L2 prefixes | L3 triples | L3 collision | max bucket(L1) | L1 hard ER | readout L5 排序 | 目标-读出 Spearman / top10 重合 | R@5 | R@10 | NDCG@5 | NDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            f"| 欧氏 A (v3 task-fusion) | {euc['stage2_metrics']['l1_distinct']} | "
            f"{euc['stage2_metrics']['distinct_l2_prefixes']} | "
            f"{euc['stage2_metrics']['distinct_l3_triples']} | "
            f"{fmt(euc['stage2_metrics']['l3_collision'])} | "
            f"{euc['stage2_metrics']['max_bucket_by_level'][0]} | "
            f"{fmt(euc['stage2_metrics']['l1_hard_er'])} | "
            f"{p3['quantization_preservation']['euclidean']['readout_distance_geometry']['levels'][-1]['ideally_ordered']} | "
            f"{fmt(p3['quantization_preservation']['euclidean']['spearman_target_vs_readout_pair_distance'],3)} / "
            f"{fmt(p3['quantization_preservation']['euclidean']['top10_neighbor_overlap_target_vs_readout'],3)} | "
            f"{fmt(euc['metrics']['R@5'])} | {fmt(euc['metrics']['R@10'])} | "
            f"{fmt(euc['metrics']['NDCG@5'])} | {fmt(euc['metrics']['NDCG@10'])} |",
            f"| 双曲 R_H_rms | {hyp['stage2_metrics']['l1_distinct']} | "
            f"{hyp['stage2_metrics']['distinct_l2_prefixes']} | "
            f"{hyp['stage2_metrics']['distinct_l3_triples']} | "
            f"{fmt(hyp['stage2_metrics']['l3_collision'])} | "
            f"{hyp['stage2_metrics']['max_bucket_by_level'][0]} | "
            f"{fmt(hyp['stage2_metrics']['l1_hard_er'])} | "
            f"{p3['quantization_preservation']['radial_hyperbolic']['readout_distance_geometry']['levels'][-1]['ideally_ordered']} | "
            f"{fmt(p3['quantization_preservation']['radial_hyperbolic']['spearman_target_vs_readout_pair_distance'],3)} / "
            f"{fmt(p3['quantization_preservation']['radial_hyperbolic']['top10_neighbor_overlap_target_vs_readout'],3)} | "
            f"{fmt(hyp['metrics']['R@5'])} | {fmt(hyp['metrics']['R@10'])} | "
            f"{fmt(hyp['metrics']['NDCG@5'])} | {fmt(hyp['metrics']['NDCG@10'])} |",
            "",
            f"**分析：** RMS 双曲 SID 通过 Stage3 碰撞门禁（L3 collision "
            f"{fmt(hyp['stage2_metrics']['l3_collision'])} < 0.4），L1 distinct="
            f"{hyp['stage2_metrics']['l1_distinct']} 与欧氏相同，但 L2/L3 独占码更少，"
            "L1 hard ER 更低（0.7387 vs 0.8080；即 L1 正命中率更高，但这是共享码增多/"
            "负命中概率也需并列看）。量化后读出几何两层都满足 level5 排序；"
            "双曲目标-读出 Spearman/近邻重合高于欧氏。但最终正式 Stage3 配对结果："
            f"hyper R@10={fmt(hyp['metrics']['R@10'])} vs euclid {fmt(euc['metrics']['R@10'])}，"
            f"delta={paired['delta_pp']:+.4f}pp，McNemar exact p={paired['mcnemar_exact_p']:.6g}，"
            f"paired bootstrap 95% CI [{paired['delta_pp_ci95_low']:+.4f}, "
            f"{paired['delta_pp_ci95_high']:+.4f}]pp；R@5/NDCG@5/NDCG@10 同步下降。"
            "逐样本诊断与正式 `test_final` 指标及 Top-10 命中数完全一致。",
            "",
            f"- Stage2 正式运行：`{hyp['stage2_run_id']}`（4 卡、1000 epochs、seed=42、exit 0）；"
            f"SID sha256 `{hyp['sid_sha256']}`。",
            f"- Stage3 checkpoint sha256：`{hyp['checkpoint_sha256']}`；layer_hits full="
            f"{hyp['layer_hits']['full']} vs 欧氏 {euc['layer_hits']['full']}。",
            f"- Top-10 命中补偿：双曲-only={p4['hit_compensation']['hyper_minus_euclid']['hyper_only']}，"
            f"欧氏-only={p4['hit_compensation']['hyper_minus_euclid']['euclid_only']}，"
            f"both={p4['hit_compensation']['hyper_minus_euclid']['both']}，"
            f"neither={p4['hit_compensation']['hyper_minus_euclid']['neither']}。",
            "- 按商品行为支持度/流行度的分层结果与成对 p 值见 `p4_stage3_results.json` 的 `strata`。",
            "- P4 跨数据集验证：Beauty/Sports 资产不在当前仓库，未执行。",
        ])
    else:
        lines.append("P4 正式 Stage3 尚未完成。")
    lines.extend([
        "",
        "## 产物",
        "",
        "- `results/research/rq3_revision2/p2_geometry_results.json`",
        "- `results/research/rq3_revision2/p3_quantization_results.json`",
        "- `results/research/rq3_revision2/p4_stage3_results.json`",
        "- `results/research/rq3_revision2/REPORT_RQ3_ITERATION2.md`",
        "- `tools/research/rq3_revision2_radial.py`, `rq3_revision2_run.py`, "
        "`rq3_revision2_p2.py`, `rq3_revision2_p3_quantization.py`, `rq3_revision2_p4.py`",
        "",
    ])
    out_path = OUT_DIR / "REPORT_RQ3_ITERATION2.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
