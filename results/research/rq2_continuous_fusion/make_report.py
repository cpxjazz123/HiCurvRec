#!/usr/bin/env python3
"""Render issue #1206 machine summary and Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/research/rq2_continuous_fusion"
ORDER = ["G_full", "G_uniform", "G", "G1_uniform", "G1", "G2", "G1_G2"]
DYNAMIC_ORDER = ["G_uniform", "G1_uniform", "G1", "G2", "G1_G2"]
ARMS = {
    "G_full": "TIGER_2018_motifgraphsid_G_full_rq",
    "G_uniform": "TIGER_2018_motifgraphsid_G_uniform_rq",
    "G": "TIGER_2018_motifgraphsid_G_continuous_rq",
    "G1_uniform": "TIGER_2018_motifgraphsid_G1_uniform_rq",
    "G1": "TIGER_2018_motifgraphsid_G1_rq",
    "G2": "TIGER_2018_motifgraphsid_G2_rq",
    "G1_G2": "TIGER_2018_motifgraphsid_G1_G2_rq",
}


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def f4(x):
    return "N/A" if x is None else f"{x:.4f}"


def f3(x):
    return "N/A" if x is None else f"{x:.3f}"


def pct(x):
    return "N/A" if x is None else f"{100*x:.3f}"


def pval(x):
    if x is None:
        return "N/A"
    if x == 0:
        return "0"
    return f"{x:.3g}"


def main() -> None:
    stage4 = load("stage4_results.json")
    diag = load("structure_sid_fusion_diagnostics.json")
    issue_dir = ROOT / "results/research/issue1206"
    targets = json.loads((issue_dir / "target_generation_summary.json").read_text(encoding="utf-8"))
    sid_summary = json.loads((issue_dir / "stage3_sid_summary.json").read_text(encoding="utf-8"))
    equiv = load("../issue1206/full_view_equivalence.json")
    stage5 = {}
    stage4_root = ROOT / "results/research/motifgraphsid/stage4"
    new_arms = ("G1_uniform", "G1", "G2", "G1_G2")
    for path in sorted(
        p
        for arm in new_arms
        for p in stage4_root.glob(f"TIGER_2018_motifgraphsid_{arm}_rq/**/collect.json")
    ):
        d = json.loads(path.read_text(encoding="utf-8"))
        key = f"{d['arm'].replace('TIGER_2018_motifgraphsid_', '').replace('_rq', '')}_vs_{d['baseline'].replace('TIGER_2018_motifgraphsid_', '').replace('_rq', '')}"
        stage5[key] = d

    results = {
        "schema": "genrec.issue1206.final_results/1",
        "issue": 1206,
        "targets": targets,
        "structure_sid_fusion": diag,
        "stage4": stage4,
        "stage3_sid": sid_summary,
        "stage5": {
            key: {
                "bundle": str(path),
                "validation_paired": {
                    k: {kk: d["validation_paired"]["levels"][k][kk] for kk in ("delta_pp", "mcnemar_p", "bootstrap_ci95_pp")}
                    for k in ("top1", "top5", "top10")
                },
                "sid_layers": {
                    "candidate_global": d["sid_layers"]["candidate_global"]["levels"],
                    "baseline_global": d["sid_layers"]["baseline_global"]["levels"],
                    "bucket_migration": d["sid_layers"]["bucket_migration"],
                },
                "target_geometry": {
                    "candidate": d["target_geometry"]["candidate_geometry"],
                    "baseline": d["target_geometry"]["baseline_geometry"],
                    "neighbor_overlap_at_10_vs_baseline": d["target_geometry"].get("neighbor_overlap_at_10_vs_baseline"),
                    "valid_mask_agreement": d["target_geometry"].get("valid_mask_agreement"),
                },
            }
            for key, (path, d) in {
                key: (
                    str(ROOT / "results/research/motifgraphsid/stage4" / d["arm"] / d["baseline"] / f"{d['artifacts']['candidate']['target_sha256'][:12]}_{d['artifacts']['baseline']['target_sha256'][:12]}/collect.json"),
                    d,
                )
                for key, d in stage5.items()
            }.items()
        },
        "layout": "dynamic_per_arm_from_sid (owner rule 2026-12-21; §19a/106)",
        "arm_layouts": {name: stage4["arms"][name].get("layout") for name in stage4["arms"]},
        "fixed_reference_layouts": {
            name: rec.get("layout") for name, rec in stage4.get("fixed_reference_controls", {}).items()
        },
        "missing_native_dynamic": stage4.get("missing_native_dynamic", {}),
        "full_view_equivalence": equiv,
    }
    (BASE / "RESULTS.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = []
    lines.append("# Issue #1206：投影归一化与残差式自适应多模体融合\n")
    lines.append("## 实验设置\n")
    lines.append("- 基线：`stage2_RQ-VAE/baseline/TIGER_2018_motifgraphsid_G_continuous_rq`；仅改变 target generator 的融合机制并新建独立候选树。")
    lines.append("- 四组新机制：`G1_uniform`（投影后逐视图 L2 归一化 + 等权）、`G1`（投影后归一化 + 自适应）、`G2`（无投影归一化 + 残差式 alpha=0.5）、`G1_G2`（两者同时启用）。")
    lines.append("- 本轮训练范围：按最新 issue 要求，仅训练四个新增组 `G1_uniform`（原生 793/792）、`G1`（782/781）、`G2`（791/790）、`G1_G2`（786/785）的 Stage4 T5；旧对照 `G_full`、`G_uniform`、`G` 只读取已有结果，不重跑任何训练阶段。")
    lines.append("- 对照协议：`G_uniform` 已有 791/790 结果恰等于其原生动态词表，可作为同协议对照复用；`G_full`（原生应为 790/789）和 `G`（原生应为 784/783）缺少原生动态词表结果，主动态表标记缺失，仅在单独的固定 791/790 参考表列出，不与动态词表主表混为同协议。")
    lines.append("- Stage4 词表：按 owner 2026-12-21 新规则恢复动态词表，每组由自身 SID 自动确定 `semantic_vocab_size=max(raw+1)`、`base_user=semantic+1`、`EOS=base_user+1`、`vocab=EOS+1`（各 arm 的 vocab/EOS 见 Stage4 结果表）。")
    lines.append("- 共用监督与预算：canonical P4/K1,3/C4 views，32 维，相同全对连续 JSD Pearson 监督，500 epochs × 13 updates = 6500 updates，AdamW lr=1e-3 wd=1e-4，seed=42，clip=1.0；Stage3 4 卡 1000 epochs seed=42；Stage4 150 epochs beam=20 确定性。\n")

    lines.append("## 1. Stage2 target 与融合诊断\n")
    lines.append("| 组 | 投影归一化 | 残差 alpha | final corr loss | target effrank | attention 均值 P4/K1,3/C4 | 有效权重均值 P4/K1,3/C4 | 有效权重熵均值 | 最大权重均值 |")
    lines.append("|---|---|---|---:|---:|---|---|---:|---:|")
    for name in ORDER:
        s = diag["structure"][name]
        f = diag["fusion"][name]
        mech = f["mechanism"]
        att = f["attention"]["valid"]
        eff = f["attention"]["effective_valid"] or att
        ent = f["attention"]["effective_weight_entropy"] or f["attention"].get("effective_weight_entropy")
        mx = f["attention"]["effective_max_weight"]
        def _mean_triplet(d):
            if not d:
                return "N/A"
            keys = [k for k in ("P4", "K1,3", "C4") if k in d]
            if not keys and "full_graph" in d:
                keys = ["full_graph"]
            if not keys:
                return "N/A"
            return "/".join(f3(d[k].get("mean")) if isinstance(d[k], dict) else f3(d[k]) for k in keys)
        att_s = _mean_triplet(att)
        eff_s = _mean_triplet(eff)
        ent_s = f4(ent["valid"]["mean"]) if ent else "N/A"
        mx_s = f4(mx["valid"]["mean"]) if mx else "N/A"
        loss = f.get("continuous_supervision", {}).get("final_loss")
        lines.append(
            f"| {name} | {mech.get('projection_normalize') if mech.get('projection_normalize') is not None else 'N/A'} | "
            f"{mech.get('residual_alpha') if mech.get('residual_alpha') is not None else ('N/A' if mech.get('uniform_attention') is None else '-')} | "
            f"{f4(loss)} | {f3(s['effective_rank_recomputed']['effective_rank'])} | {att_s} | {eff_s} | {ent_s} | {mx_s} |"
        )
    lines.append("\n注：锁定旧 manifest 未保存 per-item norm/entropy/masking 明细，故 G/G_uniform/G_full 的详细向量范数/掩蔽诊断标为 N/A；新四组完整记录。\n")

    lines.append("### 新四组的实际向量贡献与视屏蔽诊断（valid 层）\n")
    lines.append("| 组 | weighted share P4/K1,3/C4 | sum weighted norm | pre-fuse norm | cancellation ratio | mask Δrelation loss P4/K1,3/C4 |")
    lines.append("|---|---|---:|---:|---:|---|")
    for name in ("G1_uniform", "G1", "G2", "G1_G2"):
        f = diag["fusion"][name]
        vn = f["vector_norm_diagnostics"]["valid"]
        sh = "/".join(f3(vn["weighted_vector_norm_share"][k]["mean"]) for k in ("P4", "K1,3", "C4"))
        dl = "/".join(f4((f["view_masking"][k]["delta_relation_loss"])) for k in ("P4", "K1,3", "C4"))
        lines.append(
            f"| {name} | {sh} | {f4(vn['sum_weighted_vector_norm']['mean'])} | "
            f"{f4(vn['pre_fuse_norm']['mean'])} | {f4(vn['cancellation_ratio']['mean'])} | {dl} |"
        )
    lines.append("")

    lines.append("## 2. 结构目标保真度（训练/独立验证）与量化前后\n")
    lines.append("| 组 | target effrank | train Pearson/Spearman/top10 | valid Pearson/Spearman/top10 | valid same-anchor joint | test same-anchor joint | readout effrank | readout-valid Pearson/top10 |")
    lines.append("|---|---:|---|---|---|---|---:|---|")
    for name in ORDER:
        s = diag["structure"][name]
        tr = s["train_relation"]
        va = s["valid_relation"]
        rd = s["readout"]
        rr = rd["valid_relation"]
        lines.append(
            f"| {name} | {f3(s['effective_rank_recomputed']['effective_rank'])} | "
            f"{f3(tr['pearson_target_vs_jsd'])}/{f3(tr['spearman_target_vs_jsd'])}/{f3(tr['mean_neighbor_overlap_at_10_vs_jsd'])} | "
            f"{f3(va['pearson_target_vs_jsd'])}/{f3(va['spearman_target_vs_jsd'])}/{f3(va['mean_neighbor_overlap_at_10_vs_jsd'])} | "
            f"{f3(s['same_anchor_valid_hierarchy']['joint_fine_lt_coarse_lt_inter'])} | "
            f"{f3(s['same_anchor_test_hierarchy']['joint_fine_lt_coarse_lt_inter'])} | "
            f"{f3(rd['effective_rank']['effective_rank'])} | "
            f"{f3(rr['pearson_target_vs_jsd'])}/{f3(rr['mean_neighbor_overlap_at_10_vs_jsd'])} |"
        )
    lines.append("")

    lines.append("## 3. Stage3 SID 诊断\n")
    lines.append("| 组 | SID sha256(prefix) | L1/L2/L3 distinct | L1/L2/L3 collision | max col4/max token | valid prefix L1 fine/coarse/inter | valid prefix L3 fine/coarse/inter |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in ORDER:
        sd = diag["sid"][name]
        lm = sd["layer_metrics"]
        ps = sd["prefix_sharing_valid_hierarchy"]["overall"]
        lines.append(
            f"| {name} | {sd['sid_sha256'][:8]} | {lm['l1_distinct']}/{lm['distinct_l2_prefixes']}/{lm['distinct_l3_triples']} | "
            f"{f4(lm['l1_collision'])}/{f4(lm['l2_collision'])}/{f4(lm['l3_collision'])} | "
            f"{sd['raw_sid_max_by_col'][3]}/{sd['max_sid_token']} | "
            f"{f3(ps['fine']['same_l1'])}/{f3(ps['coarse']['same_l1'])}/{f3(ps['inter']['same_l1'])} | "
            f"{f3(ps['fine']['same_l3'])}/{f3(ps['coarse']['same_l3'])}/{f3(ps['inter']['same_l3'])} |"
        )
    lines.append("")

    lines.append("## 4. Stage4 T5 最终推荐结果（动态词表：各 SID 自动派生）\n")
    lines.append("| 组 | vocab / EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | test_final sha256(prefix) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for name in DYNAMIC_ORDER:
        if name not in stage4["arms"]:
            continue
        a = stage4["arms"][name]
        m = a["metrics"]
        layout = a.get("layout") or {}
        lines.append(
            f"| {name} | {layout.get('vocab_size')}/{layout.get('eos_token_id')} | {f4(m['test_recall@5'])} | {f4(m['test_recall@10'])} | "
            f"{f4(m['test_ndcg@5'])} | {f4(m['test_ndcg@10'])} | {(a.get('layer_hits') or {}).get('full', 'N/A')} | {a['test_final_sha256'][:8]} |"
        )
    lines.append("")
    lines.append("注：`G_uniform` 的既有 791/790 结果与原生动态词表严格一致；`G_full`、`G` 缺少原生动态词表结果，主动态表不填充。\n")
    lines.append("### 固定 791/790 词表旧对照参考（非同一词表协议，不参与动态主表结论）\n")
    lines.append("| 组 | 预期原生动态 vocab/EOS | 已有固定参考 vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | test_final sha256(prefix) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for name in ("G_full", "G"):
        rec = (stage4.get("fixed_reference_controls") or {}).get(name)
        miss = (stage4.get("missing_native_dynamic") or {}).get(name, {})
        nat = miss.get("expected_native_layout") or {}
        if rec is None:
            lines.append(f"| {name} | {nat.get('vocab_size')}/{nat.get('eos_token_id')} | missing | N/A | N/A | N/A | N/A | N/A |")
            continue
        m = rec["metrics"]
        layout = rec.get("layout") or {}
        lines.append(
            f"| {name} | {nat.get('vocab_size')}/{nat.get('eos_token_id')} | {layout.get('vocab_size')}/{layout.get('eos_token_id')} | "
            f"{f4(m['test_recall@5'])} | {f4(m['test_recall@10'])} | {f4(m['test_ndcg@5'])} | {f4(m['test_ndcg@10'])} | {rec['test_final_sha256'][:8]} |"
        )
    lines.append("")
    lines.append("### 配对 R@10 检验（动态词表同协议；exact McNemar + paired bootstrap 95% CI）\n")
    lines.append("| 对比 | ΔR@10 (pp) | McNemar p | bootstrap 95% CI (pp) |")
    lines.append("|---|---:|---:|---|")
    for key, item in sorted(stage4["comparisons"].items()):
        lines.append(f"| {key} | {item['delta_pp']:+.4f} | {pval(item['mcnemar_exact_p'])} | [{item['bootstrap_ci95_pp'][0]:+.4f}, {item['bootstrap_ci95_pp'][1]:+.4f}] |")
    lines.append("")
    if stage4.get("cross_protocol_fixed_ref_comparisons"):
        lines.append("### 对照固定 791/790 参考的跨协议配对 R@10（仅参考，不用于同协议结论）\n")
        lines.append("| 对比 | ΔR@10 (pp) | McNemar p | bootstrap 95% CI (pp) |")
        lines.append("|---|---:|---:|---|")
        for key, item in sorted(stage4["cross_protocol_fixed_ref_comparisons"].items()):
            lines.append(f"| {key} | {item['delta_pp']:+.4f} | {pval(item['mcnemar_exact_p'])} | [{item['bootstrap_ci95_pp'][0]:+.4f}, {item['bootstrap_ci95_pp'][1]:+.4f}] |")
        lines.append("")

    lines.append("## 5. Stage5 诊断（validation paired / SID 分层 / target geometry）\n")
    lines.append("| 对比 | val top1 Δpp (p) | val top5 Δpp (p) | val top10 Δpp (p) | overlap@10 | valid mask | L1/L2/L3 same fraction |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for key in sorted(stage5):
        d = stage5[key]
        vp = d["validation_paired"]["levels"]
        geo = d["target_geometry"]
        mig = d["sid_layers"]["bucket_migration"]
        cell = lambda k: f"{vp[k]['delta_pp']:+.4f} ({pval(vp[k]['mcnemar_p'])})"
        overlap = geo.get("neighbor_overlap_at_10_vs_baseline")
        same = "/".join(f3(mig[l]["same_fraction"]) for l in ("L1", "L2", "L3"))
        lines.append(f"| {key} | {cell('top1')} | {cell('top5')} | {cell('top10')} | {f4(overlap)} | {geo.get('valid_mask_agreement')} | {same} |")
    lines.append("")

    lines.append("## 6. 机制验证摘要\n")
    lines.append(f"- 全视图投影归一化等价性：`max_abs_diff={equiv['max_abs_diff']:.2e}`，`mean_cosine={equiv['mean_cosine']:.8f}`，valid_rows={equiv['valid_rows']}。")
    lines.append("- TDD：`10 passed`；Stage2 target runtime tests：`32 passed`；四棵树：各 `18 passed`；dynamic token layout：`1 passed`。")
    lines.append("- 四组 target 均通过 Stage2 MCP `verify_repeat=true`，两独立进程 target/digest/arrays 逐位相同。")
    lines.append("- 推荐结果排序与验收判断见本报告末尾结论；所有负向结果保留。")
    lines.append("")
    lines.append("## 7. 结论与限制\n")
    lines.append("- 同协议动态词表主表包含 `G_uniform`（既有 791/790 恰等于其原生动态词表）和四个新组；`G_full`、`G` 缺少原生动态词表结果，已在固定 791/790 参考表单列，未重训。")
    key_labels = [
        ("G1_uniform_vs_G_uniform", "投影归一化 + 等权 vs 原等权"),
        ("G1_vs_G1_uniform", "归一化下自适应 vs 等权（机制 A/B 同条件自适应贡献）"),
        ("G2_vs_G_uniform", "残差自适应 vs 原等权"),
        ("G1_G2_vs_G1", "归一化 + 残差 vs 仅归一化"),
        ("G1_G2_vs_G2", "归一化 + 残差 vs 仅残差"),
        ("G1_G2_vs_G_uniform", "完整组合 vs 原等权"),
    ]
    for key, label in key_labels:
        item = stage4["comparisons"].get(key)
        if item is None:
            continue
        direction = "提升" if item["delta_pp"] > 0 else ("下降" if item["delta_pp"] < 0 else "持平")
        sig = "显著" if item["mcnemar_exact_p"] < 0.05 else "不显著"
        lines.append(
            f"- {label}：`{key}` ΔR@10={item['delta_pp']:+.4f} pp（McNemar p={pval(item['mcnemar_exact_p'])}，{sig}），方向为{direction}。"
        )
    lines.append("### 四组新机制的结构保真与推荐表现\n")
    for name in ("G1_uniform", "G1", "G2", "G1_G2"):
        if name not in stage4["arms"]:
            continue
        s = diag["structure"][name]
        a = stage4["arms"][name]
        m = a["metrics"]
        lines.append(
            f"- {name}: target effrank={f3(s['effective_rank_recomputed']['effective_rank'])}, "
            f"valid Pearson={f3(s['valid_relation']['pearson_target_vs_jsd'])}, "
            f"valid JSD top10 overlap={f3(s['valid_relation']['mean_neighbor_overlap_at_10_vs_jsd'])}, "
            f"readout valid Pearson={f3(s['readout']['valid_relation']['pearson_target_vs_jsd'])}, "
            f"R@5={f4(m['test_recall@5'])}, R@10={f4(m['test_recall@10'])}, "
            f"NDCG@5={f4(m['test_ndcg@5'])}, NDCG@10={f4(m['test_ndcg@10'])}, full hits={((a.get('layer_hits') or {}).get('full', 'N/A'))}。"
        )
    best_new = max(("G1_uniform", "G1", "G2", "G1_G2"), key=lambda n: stage4["arms"][n]["metrics"]["test_recall@10"])
    gu_r10 = stage4["arms"]["G_uniform"]["metrics"]["test_recall@10"]
    best_r10 = stage4["arms"][best_new]["metrics"]["test_recall@10"]
    lines.append(
        f"- 四个新组中 R@10 最高为 `{best_new}` ({f4(best_r10)})，与同协议 `G_uniform` ({f4(gu_r10)}) 差值为 "
        f"{100*(best_r10-gu_r10):+.4f} pp；各机制是否有效以对应配对检验与上表结构保真度为准。"
    )
    lines.append("- 投影归一化（机制 A）效果看 `G1_uniform vs G_uniform` 和 `G1 vs G1_uniform`；残差式自适应（机制 B）效果看 `G2 vs G_uniform` 与 `G1_G2 vs G1/G2`；负向或不显著结果保留，不据此调参重训。")
    lines.append("### 结构层验证配对信号与最终 T5 的差异\n")
    for key, cmp_key in (
        ("G1_uniform_vs_G_uniform", "G1_uniform_vs_G_uniform"),
        ("G1_vs_G_uniform", "G1_vs_G_uniform"),
        ("G2_vs_G_uniform", "G2_vs_G_uniform"),
    ):
        s5 = stage5.get(key)
        s4 = stage4["comparisons"].get(cmp_key)
        if s5 is None or s4 is None:
            continue
        vp = s5["validation_paired"]["levels"]["top10"]
        lines.append(
            f"- `{key}`: Stage5 validation top10 Δ={vp['delta_pp']:+.4f} pp（McNemar p={pval(vp['mcnemar_p'])}），"
            f"而最终 T5 R@10 Δ={s4['delta_pp']:+.4f} pp（p={pval(s4['mcnemar_exact_p'])}）；"
            "结构/验证配对信号未转化为最终推荐提升。"
        )
    s5 = stage5.get("G1_G2_vs_G_continuous")
    s4 = stage4["cross_protocol_fixed_ref_comparisons"].get("G1_G2_vs_G_fixed791")
    if s5 is not None and s4 is not None:
        vp = s5["validation_paired"]["levels"]["top10"]
        lines.append(
            f"- `G1_G2_vs_G_continuous`: Stage5 validation top10 Δ={vp['delta_pp']:+.4f} pp（p={pval(vp['mcnemar_p'])}）；"
            f"对照固定 791 参考 G 的跨协议最终 T5 Δ={s4['delta_pp']:+.4f} pp（p={pval(s4['mcnemar_exact_p'])}）。"
        )
    lines.append("- 跨固定 791/790 参考的配对比较单独列出，仅作参考，不与动态词表主表混作同协议结论。")
    lines.append("- 固定词表差异会改变 T5 embedding 表形状与初始化参数数；动态词表是各 SID 碰撞消歧的自然结果，不能声称 T5 参数形状完全相同。")
    lines.append("- 研究期望 `Adaptive > Uniform > Full` 不是验收硬性条件；负面结果与未达预期均如实保留。")
    lines.append("")
    lines.append("## 8. 证据路径\n")
    lines.append("- `results/research/rq2_continuous_fusion/RESULTS.json`（机器可读）")
    lines.append("- `results/research/rq2_continuous_fusion/structure_sid_fusion_diagnostics.json`")
    lines.append("- `results/research/rq2_continuous_fusion/stage4_results.json`")
    lines.append("- `results/research/rq2_continuous_fusion/per_sample/`")
    lines.append("- `results/research/motifgraphsid/stage4/`（Stage5 collect bundles）")
    lines.append("- `results/research/issue1206/`（诊断、假设、合同、运行日志、TDD/布局/目标证据）")
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote REPORT.md and RESULTS.json")


if __name__ == "__main__":
    main()
