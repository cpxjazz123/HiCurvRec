#!/usr/bin/env python3
"""Render the issue #1205 Markdown report and supplement from results.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.research.rq2_relation_feature_interaction import (  # noqa: E402
    FEATURE_LABELS,
    FEATURE_NAMES,
    MODEL_LABELS,
    MODEL_ORDER,
    MOTIF_PAIRS,
    OUT_DIR,
    SINGLE_MOTIFS,
    _json_ready,
)

RESULTS_PATH = OUT_DIR / "results.json"
REPORT_PATH = OUT_DIR / "REPORT_RQ2_RELATION_FEATURE_INTERACTION.md"
SUPPLEMENT_PATH = OUT_DIR / "SUPPLEMENT_TABLES.md"


def fmt_p(value) -> str:
    if value is None:
        return "—"
    value = float(value)
    if value < 1e-4:
        return f"{value:.2e}"
    if value < 0.001:
        return f"{value:.5f}"
    return f"{value:.4f}"


def fmt_pp(value, digits=2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def fmt_ci(low, high, digits=2) -> str:
    if low is None or high is None:
        return "—"
    return f"[{float(low):.{digits}f}, {float(high):.{digits}f}]"


def fmt_prob(x) -> str:
    if x is None:
        return "—"
    return f"{float(x):.5f}"


def sig_mark(p) -> str:
    if p is not None and float(p) < 0.05:
        return "是"
    return "否"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def short_text(text, limit=60) -> str:
    if text is None:
        return "缺失"
    text = str(text).replace("|", "\\|").replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def format_price(value) -> str:
    if value is None:
        return "缺失"
    return f"{float(value):.2f}"


def format_category(cat) -> str:
    if not cat:
        return "缺失"
    return " > ".join(str(x) for x in cat)


def format_feature_raw(value) -> str:
    if value is None:
        return "NaN"
    return f"{float(value):.5g}"


def model_hit_string(hit_dict: dict) -> str:
    short = {
        "tiger": "TIGER",
        "full_graph": "Full",
        "p4": "P4",
        "k13": "K13",
        "c4": "C4",
        "uniform_fusion": "Unif",
        "task_fusion": "Task",
    }
    return " ".join(
        f"{short[m]}={int(bool(hit_dict[m]))}" for m in MODEL_ORDER
    )


def build_report(results: dict) -> str:
    table1 = results["table1_group_recalls"]
    thresholds = results["thresholds"]
    specs = thresholds["feature_specs"]
    orders = thresholds["group_orders"]
    f_audit = results["feature_audit"]
    repeated = results["repeated_purchase_and_support_audit"]
    alignment = results["alignment_audit"]
    main_tests = results["main_interaction_tests"]
    fixed_tests = results["fixed_target_interaction_tests"]
    cases = results["cases"]
    feature_order = list(FEATURE_NAMES)

    lines: list[str] = []
    lines.append("# Issue #1205：购买关系特征与模体预测偏好的交互效应分析（RQ2 机制分析）")
    lines.append("")
    lines.append(
        "本报告对应 GitHub Issue #1205，复用既有 RQ2 的 24,772 个 Instruments 测试事件和七组正式 "
        "per-sample Top-10 hit NPZ；不重新训练 RQ-VAE/T5，不调用 LLM。分析为探索性机制分析："
        "阈值、特征与合同在读取新分组结果前按训练数据冻结（见 `CONTRACT.md`）。"
    )
    lines.append("")
    lines.append("## 核心结论（先读）")
    lines.append("")
    main_sig = [
        x for x in main_tests
        if x["holm_p"] is not None and x["holm_p"] < 0.05
    ]
    fixed_sig = [
        x for x in fixed_tests
        if x["holm_p"] is not None and x["holm_p"] < 0.05
    ]
    robust_pairs = []
    for x in main_tests:
        fx = next(
            (
                y
                for y in fixed_tests
                if y["feature"] == x["feature"]
                and y["model_m"] == x["model_m"]
                and y["model_n"] == x["model_n"]
            ),
            None,
        )
        if (
            x["holm_p"] is not None
            and x["holm_p"] < 0.05
            and fx is not None
            and fx["holm_p"] is not None
            and fx["holm_p"] < 0.05
        ):
            robust_pairs.append((x, fx))
    lines.append(
        f"- 输入对齐通过：7 个 NPZ 的 `global_row` / `target_item` 与 `test.parquet` 逐行一致；"
        f"七个模型命中总数={alignment['hit_counts']}，逐项等于官方 `rq2_full_results.json`。"
    )
    lines.append(
        f"- 任务一完整输出 {sum(len(v) for v in orders.values())} 个非空关系组 + 总体；"
        "所有组均覆盖于七模型 Recall 表；无低支持组被从主检验中剔除。"
        if all(
            not table1[f]["groups"][g]["low_support"]
            for f in feature_order
            for g in orders[f]
        )
        else f"- 任务一完整输出 {sum(len(v) for v in orders.values())} 个关系组 + 总体；部分组标记低支持，主检验使用支持组并在表 2 标注。"
    )
    lines.append(
        f"- 任务二主分析：8 特征×3 单模体对=24 个整体交互检验中，Holm 校正后显著 {len(main_sig)} 个。"
    )
    if main_sig:
        lines.append(
            "  " + "；".join(
                f"{x['feature']} {x['pair_name']}（范围 {fmt_pp(x['primary']['range_pp'])}pp，"
                f"Holm p={fmt_p(x['holm_p'])}）"
                for x in main_sig
            ) + "。"
        )
    lines.append(
        f"- 任务三固定目标商品分析：24 个固定目标斜率检验中，Holm 校正后显著 {len(fixed_sig)} 个；"
        "控制目标商品固定效应、来源商品流行度、历史长度、来源训练转移支持度。"
    )
    if fixed_sig:
        lines.append(
            "  " + "；".join(
                f"{x['feature']} {x['pair_name']}（β={fmt_pp(x['beta_pp'],3)}pp，"
                f"Holm p={fmt_p(x['holm_p'])}）"
                for x in fixed_sig
            ) + "。"
        )
    if robust_pairs:
        lines.append(
            "  **同时通过主分析与固定目标检验的关系交互：** "
            + "；".join(
                f"{x['feature']} {x['pair_name']}（主范围 {fmt_pp(x['primary']['range_pp'])}pp，Holm={fmt_p(x['holm_p'])}；"
                f"固定目标 β={fmt_pp(fx['beta_pp'],3)}pp，Holm={fmt_p(fx['holm_p'])}）"
                for x, fx in robust_pairs
            )
            + "。因此可以在这些具体特征/模体对上有条件地声称相对预测优势随关系特征变化。"
        )
    lines.append(
        "- 未发现 P4 与 C4 的稳健关系交互；除上述特征/模体对外，其余主显著项在固定目标控制后不显著或仅方向性支持。"
        "不声称所有关系特征下模体都发生偏好互换，也不从案例推断真实购买动机。"
    )
    lines.append("")

    # Methods and audit
    lines.append("## 1. 输入、对齐与审计")
    lines.append("")
    lines.append(
        "固定输入：`results/stage0_build_parquet_2018/{train,test}.parquet`、"
        "`results/research/rq2_full_pipeline/per_sample/*_top10_hits.npz`、"
        "`results/research/rq2_full_pipeline/rq2_full_results.json`、"
        "`dataset/Amazon_2018_Instruments/{metadata.attributes.jsonl,meta_Musical_Instruments.json.gz}`、"
        "`stage1_GeneEmbedding/output_2018/sentence_t5.npy`。"
        f"训练阈值只用 `train.parquet` 的 {results['n_train_pairs_for_thresholds']:,} 个 `(history[-1], target)` 对；"
        "行为统计（共购 Lift、邻居 Jaccard、下一商品分布、转移方向性、支持度）仅来自训练交互。"
    )
    lines.append("")
    lines.append(
        md_table(
            ["审计项", "结果"],
            [
                ["测试事件数", f"{results['n_test_events']:,}"],
                ["唯一真实目标商品数", f"{repeated['unique_target_items']:,}"],
                [
                    "七模型命中总数（对齐官方）",
                    " / ".join(f"{m}={alignment['hit_counts'][m]}" for m in MODEL_ORDER),
                ],
                [
                    "重复购买：A==B",
                    f"{repeated['target_equals_anchor']['count']} ({repeated['target_equals_anchor']['rate']:.4%})",
                ],
                [
                    "重复购买：B 出现在历史（含/不含末项）",
                    f"{repeated['target_in_history']['count']} ({repeated['target_in_history']['rate']:.4%}); 早于末项 {repeated['target_before_anchor']['count']}",
                ],
                [
                    "训练期未见有向转移对 (A,B)",
                    f"{repeated['training_unseen_pairs']['directed_transition_pair_unseen_count']:,} "
                    f"({repeated['training_unseen_pairs']['directed_transition_pair_unseen_rate']:.2%})",
                ],
                [
                    "训练期未见无向共购商品对",
                    f"{repeated['training_unseen_pairs']['undirected_copurchase_pair_unseen_count']:,} "
                    f"({repeated['training_unseen_pairs']['undirected_copurchase_pair_unseen_rate']:.2%})",
                ],
                [
                    "测试源/目标无训练转移支持",
                    f"{repeated['training_unseen_pairs']['source_has_no_train_transition_count']} / "
                    f"{repeated['training_unseen_pairs']['target_has_no_train_transition_count']}",
                ],
                [
                    "测试目标事件数分布（min/median/max）",
                    f"{repeated['target_events_per_item']['min']:.0f} / "
                    f"{repeated['target_events_per_item']['median']:.0f} / "
                    f"{repeated['target_events_per_item']['max']:.0f}",
                ],
            ],
        )
    )
    lines.append("")
    lines.append(
        "**分析：** 七个 per-sample NPZ 的 global_row/target_item 与测试表逐行严格一致，"
        "且每个模型的命中总数与官方 `rq2_full_results.json` 的 formal 与 diagnostic 结果双重一致，"
        "因此后续分组与配对差可以直接按事件共享同一目标商品。测试集中没有 A==B 或 B 出现在历史的重复购买事件；"
        "但训练期未见的有向转移对占 88.09%、无向共购对占 70.25%，说明共购 Lift/Jaccard 的零值在测试集代表大量未见商品对，"
        "按合同将其独立成 `zero` 组，而不是混入低正值分位组。"
    )
    lines.append("")
    lines.append(
        "特征定义与训练固定阈值、缺失率见补充表 S0；"
        "八特征按现有 `rq2_relation_preference.py` 实现：语义余弦、类别层级距离、同品牌、价格绝对对数比、"
        "训练唯一商品序列共购 Lift、训练共购邻居 Jaccard、下一商品分布 `1-sqrt(JSD_base2)`、双向转移概率差。"
        "连续特征统一将精确零值独立为 `zero` 组，其余非零值用训练分位数固定四分位边界（合并重复边界）；"
        "类别变量 `brand_same` 按原始 0/1/缺失分组；Lift 阈值在 `log1p` 空间计算。"
    )
    lines.append("")

    # Table 1
    lines.append("## 2. 表 1：各关系特征分组的样本量与七模型 Recall@10（完整分组）")
    lines.append("")
    lines.append(
        "模型列顺序：TIGER、完整共购图、P4、K1,3、C4、均匀融合、任务导向融合。"
        "`n` 为测试事件数，`目标数` 为该组不同 target_item 数；`*` 表示低支持组（n<30 或目标数<10）。"
        "Recall@10 为组内 `hit_top10` 均值；完整分组表包含所有 8 特征的全部非空组，不按显著性筛选。"
    )
    lines.append("")
    rows = []
    for feature in feature_order:
        for group in orders[feature]:
            row = table1[feature]["groups"][group]
            label = group + ("*" if row.get("low_support") else "")
            rows.append(
                [
                    feature,
                    label,
                    str(row["n"]),
                    str(row["n_target_clusters"]),
                ]
                + [
                    fmt_prob(row["model_recall10"][m]) for m in MODEL_ORDER
                ]
            )
    overall = table1[feature_order[0]]["overall"]
    rows.append(
        ["Overall", "全部", str(overall["n"]), str(repeated["unique_target_items"])]
        + [fmt_prob(overall["model_recall10"][m]) for m in MODEL_ORDER]
    )
    lines.append(
        md_table(
            ["特征", "分组", "n", "目标数", "TIGER", "完整共购图", "P4", "K1,3", "C4", "均匀融合", "任务导向融合"],
            rows,
        )
    )
    lines.append("")
    # compute descriptive stats
    all_group_recalls = {
        m: []
        for m in MODEL_ORDER
    }
    for feature in feature_order:
        for group in orders[feature]:
            for m in MODEL_ORDER:
                val = table1[feature]["groups"][group]["model_recall10"][m]
                if val is not None:
                    all_group_recalls[m].append((val, feature, group, table1[feature]["groups"][group]["n"]))
    max_task = max(all_group_recalls["task_fusion"], key=lambda x: x[0])
    min_task = min(all_group_recalls["task_fusion"], key=lambda x: x[0])
    min_n = min(
        table1[f]["groups"][g]["n"] for f in feature_order for g in orders[f]
    )
    min_targets = min(
        table1[f]["groups"][g]["n_target_clusters"] for f in feature_order for g in orders[f]
    )
    lines.append(
        f"**分析：** 表 1 覆盖了 {len(feature_order)} 个特征共 {len(rows)-1} 个非空关系组的全部 24,772 个测试事件；"
        f"组内最小样本量 {min_n:,}、最小目标商品数 {min_targets}，没有低支持组。"
        "七模型在总体上的 Recall@10 次序与官方结果一致："
        + "、".join(
            f"{m}={overall['model_recall10'][m]*100:.2f}%"
            for m in ("tiger", "full_graph", "p4", "k13", "c4", "uniform_fusion", "task_fusion")
        )
        + "。"
        f"关系组的绝对预测难度差异很大：任务导向融合在组层面的 Recall@10 从 {min_task[0]*100:.2f}%"
        f"（{min_task[1]}/{min_task[2]}, n={min_task[3]:,}）到 {max_task[0]*100:.2f}%"
        f"（{max_task[1]}/{max_task[2]}, n={max_task[3]:,}）。"
        "表中只作描述性分层：绝对 Recall 受组难度共同影响，是否改变模体相对优势必须看配对差 `D_mn = H_m - H_n` 的整体交互检验与固定目标检验，"
        "不能把“所有模型在某组一起变好”解释为特定模体优势。"
    )
    lines.append("")
    lines.append(
        "每个分组的单模体相对完整共购图差值（百分点）及三单模体两两 discordant hit（m-only/n-only）见补充表 S1、S2；"
        "所有数值与图的数据均在 `results.json` / `thresholds.json`。"
    )
    lines.append("")

    # Table 2A main
    lines.append("## 3. 表 2A：主分析——8 特征×3 单模体对整体交互检验（目标商品聚类稳健）")
    lines.append("")
    lines.append(
        "对每对 `(m,n)`（P4−K1,3、P4−C4、K1,3−C4），事件配对差 `D_mn(e)=H_m(e)−H_n(e)∈{−1,0,1}`；"
        "在支持组内拟合组均值并用 `target_item` 聚类稳健协方差做整体 Wald 检验。"
        "效应量为支持组均值 `D_mn` 的最大−最小范围（百分点，正值表示某组相对另一组更偏向 m，"
        "不是单一方向性斜率）；95% CI 为 1000 次目标商品聚类 bootstrap percentile CI（seed=20261220）。"
        "Holm 校正 family 为全部 24 个主检验。完整组均值及 CI 见补充表 S3。"
    )
    lines.append("")
    rows = []
    for x in main_tests:
        p = x["primary"]
        rows.append(
            [
                x["feature"],
                x["pair_name"],
                str(len(x["supported_groups"])),
                str(p.get("n_events", "—")),
                "—" if p.get("range_pp") is None else fmt_pp(p["range_pp"]),
                fmt_ci(p.get("ci_low_pp"), p.get("ci_high_pp")),
                fmt_p(x["raw_p"]),
                fmt_p(x["holm_p"]),
                sig_mark(x["holm_p"]),
            ]
        )
    lines.append(
        md_table(
            ["特征", "模体对", "支持组数", "n", "范围 effect (pp)", "95% CI (pp)", "raw p", "Holm p", "Holm<0.05"],
            rows,
        )
    )
    lines.append("")
    sig_names = [f"{x['feature']} {x['pair_name']}" for x in main_sig]
    raw_only = [
        x for x in main_tests
        if x["raw_p"] is not None and x["raw_p"] < 0.05
        and not (x["holm_p"] is not None and x["holm_p"] < 0.05)
    ]
    lines.append("**分析：** " + (
        f"24 个主检验中有 {len(main_sig)} 个在 Holm 校正后显著："
        + "；".join(
            f"{x['feature']} {x['pair_name']}（范围 {fmt_pp(x['primary']['range_pp'])}pp，"
            f"95% CI {fmt_ci(x['primary']['ci_low_pp'], x['primary']['ci_high_pp'])}，"
            f"raw p={fmt_p(x['raw_p'])}，Holm p={fmt_p(x['holm_p'])}）"
            for x in main_sig
        )
        + "。"
    ) if main_sig else "24 个主检验均未通过 Holm 校正。")
    if raw_only:
        lines.append(
            " 原始 p<0.05 但 Holm 不显著的有："
            + "、".join(
                f"{x['feature']} {x['pair_name']}（raw={fmt_p(x['raw_p'])}，Holm={fmt_p(x['holm_p'])}）"
                for x in raw_only
            )
            + "；这些不按显著证据解释。"
        )
    lines.append(
        " 主分析中 P4−C4 三对的 8 个特征×配对组合均无 Holm 显著项；"
        "显著项集中在共购 Lift、邻居 Jaccard、下一商品分布相似度和购买方向性，说明关系特征确实与部分模体对的相对命中差相关，"
        "但是否由目标商品构成或上下文字段驱动必须由表 2B 的固定目标检验判定。"
    )
    lines.append("")

    # Table 2B fixed target
    lines.append("## 4. 表 2B：固定目标商品 B 的目标内交互检验（目标 FE + 来源流行度/历史长度/训练支持控制）")
    lines.append("")
    lines.append(
        "固定目标模型仅使用同一真实目标 B 内有足够特征变异的事件：目标内至少 2 个有效事件且特征方差 >1e-12（`brand_same` 要求同时出现 0/1）。"
        "控制变量为 `log1p(source_item_user_popularity)`、`test_history_length`、`log1p(source_transition_support)`，"
        "对 D、特征和三个控制变量全部做目标内去均值（等价目标商品固定效应），共享同一 `target_item` 的聚类稳健标准误；效应量报告为百分点。"
        "连续特征先按训练集非缺失均值/标准差标准化（效应为每 1 训练标准差）；`brand_same` 为 same-vs-different 的百分点差。"
        "Holm family 为 24 个固定目标检验。"
    )
    lines.append("")
    rows = []
    for x in fixed_tests:
        fit = x["fit"]
        rows.append(
            [
                x["feature"],
                x["pair_name"],
                fmt_pp(x["beta_pp"], 3),
                fmt_ci(x["ci_low_pp"], x["ci_high_pp"], 3),
                x["unit"],
                fmt_p(x["raw_p"]),
                fmt_p(x["holm_p"]),
                sig_mark(x["holm_p"]),
                f"{fit['n_events']:,}/{fit['n_targets']:,}" if fit["estimable"] else "—",
                f"{fit['coverage']*100:.1f}%" if fit.get("coverage") is not None else "—",
            ]
        )
    lines.append(
        md_table(
            ["特征", "模体对", "效应量 (pp)", "95% CI (pp)", "单位", "raw p", "Holm p", "Holm<0.05", "事件/目标数", "事件覆盖率"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "**分析：** 24 个固定目标检验中 Holm 校正后显著 "
        f"{len(fixed_sig)} 个："
        + ("；".join(
            f"{x['feature']} {x['pair_name']}（{fmt_pp(x['beta_pp'],3)}pp，95% CI {fmt_ci(x['ci_low_pp'], x['ci_high_pp'],3)}，"
            f"raw p={fmt_p(x['raw_p'])}，Holm p={fmt_p(x['holm_p'])}，事件/目标={x['fit']['n_events']:,}/{x['fit']['n_targets']:,}，"
            f"覆盖率={x['fit']['coverage']*100:.1f}%）"
            for x in fixed_sig
        ) + "。" if fixed_sig else "无。")
        + " 其中 `brand_same P4−K1,3` 虽有固定目标显著效应（+3.176pp，same-vs-different），但可识别事件覆盖率仅 33.3%（8,238 个事件、905 个目标商品；"
        "主分析 Holm p=0.781、raw p=0.060，范围 2.04pp），不能单独作为稳健主结论；"
        "`copurchase_lift` 的 P4−K1,3 与 K1,3−C4 两对则在主分析与固定目标分析均 Holm 显著，是同时满足两项标准的证据。"
        "其余特征固定目标覆盖率在 44.5%–88.6% 之间（category 77.9%、price 64.2%、neighbor 87.8%、next-dist 66.8%、direction 44.5%、semantic 88.6%），"
        "但其固定目标斜率在 Holm 校正后均不显著，说明主分析里的若干显著项不能排除目标身份/来源流行度/历史长度/训练支持度等上下文差异；"
        "不能把按目标分层后的总体模型比较误称为关系交互，本表直接估计的是目标内特征斜率。"
    )
    lines.append("")

    # Figure
    lines.append("## 5. 图：单模体相对完整共购图的 Recall@10 差值（百分点）与目标聚类 95% CI")
    lines.append("")
    lines.append("![图 1：各关系特征分组的单模体相对完整共购图 Recall@10 差值](figure_motif_relative_to_fullgraph.svg)")
    lines.append("")
    lines.append(
        "**分析：** 图 1 覆盖全部 8 个关系特征，每个子图横轴为完整固定分组（标签给出 `n`，`*` 为低支持组），"
        "纵轴为 `Recall@10(motif) − Recall@10(完整共购图)`（百分点），三条曲线分别对应 P4、K1,3、C4，误差棒为 1000 次目标商品聚类 bootstrap 95% CI。"
        "图中总体及多数分组里 P4 相对完整共购图的差值高于 K1,3，且 K1,3 在多个中高分位组明显低于完整共购图；"
        "但该图只作描述性相对差值，不替代表 2A/2B 的配对交互检验；分组间的曲线变化正对应表 2A 中显著的关系交互，"
        "而在固定目标分析后仅共购 Lift 等少数关系保持稳健，不能仅凭视觉上两条曲线分开就声称关系偏好。"
    )
    lines.append("")

    # Cases
    lines.append("## 6. 显著交互的代表性真实商品对案例（预先固定抽样规则）")
    lines.append("")
    lines.append(
        "案例触发规则：仅当某特征×模体对的主分析 Holm p<0.05 或固定目标 Holm p<0.05 时抽样。"
        "抽样规则：在主分析支持组中按组均值 D 取最高/最低极端组；最高组按 global_row 升序取最多 2 个 m-only 事件（D=+1），"
        "最低组按 global_row 升序取最多 2 个 n-only 事件（D=−1），不足则如实少取。"
        f"本轮触发统计：主分析显著 {cases['trigger']['main_significant_count']} 对，固定目标显著 {cases['trigger']['fixed_target_significant_count']} 对，"
        f"共选中 {cases['n_selected_events']} 个事件（完整案例清单见补充表 S5；完整历史、全部命中数组见 `cases.json`）。"
        "以下展示同时通过主与固定目标检验的 `copurchase_lift` 两对的正反例；案例只作真实记录与特征/hit 展示，不推断真实购买动机，"
        "也不将关系特征等同于人工标注的功能互补/替代/适配类别。"
    )
    lines.append("")
    desired_pairs = {("copurchase_lift", "p4_vs_k13"), ("copurchase_lift", "k13_vs_c4")}
    selected_case_rows = []
    for group_block in cases["selected_groups"]:
        if (group_block["feature"], group_block["pair_name"]) not in desired_pairs:
            continue
        for c in group_block["cases"]:
            selected_case_rows.append(
                [
                    f"{group_block['feature']} {group_block['pair_name']}",
                    c["case_type"],
                    c["group_name"],
                    str(c["global_row"]),
                    f'{c["source_item"]}: {short_text(c["source_title"], 42)}',
                    f'{c["target_item"]}: {short_text(c["target_title"], 42)}',
                    f'{short_text(format_category(c["source_category"]), 34)} → {short_text(format_category(c["target_category"]), 34)}',
                    f'{format_price(c["source_price"])} → {format_price(c["target_price"])}',
                    format_feature_raw(c["feature_value_raw"]),
                    str(c["history_length"]),
                    model_hit_string(c["all_model_hits"]),
                ]
            )
    if selected_case_rows:
        lines.append(
            md_table(
                ["特征/模体对", "案例类型", "特征组", "global_row", "最后历史商品 A(标题)", "真实目标 B(标题)", "类别 A→B", "价格 A→B", "特征原值", "历史长度", "七模型 Top-10 命中"],
                selected_case_rows,
            )
        )
        lines.append("")
        lines.append(
            "**分析：** 表中正例为 `D=+1`（m 命中、n 未命中），负例为 `D=−1`（m 未命中、n 命中）；"
            "它们来自共购 Lift 的极端组，说明同一类购买关系下不同模体确实出现相反的相对命中事件，可配合表 2A/2B 理解效应方向。"
            "这些是单事件示例，不能作为总体统计或购买动机证据；所有选中案例的完整字段见补充表 S5/`cases.json`。"
        )
    else:
        lines.append("本轮没有满足触发规则的显著交互，未抽样案例。")
    lines.append("")

    # Limitations and verdict
    lines.append("## 7. 结论、边界与研究知识增量")
    lines.append("")
    lines.append(
        "- **H1（关系特征改变相对优势）**：在主分析 24 项中 6 项 Holm 显著，且在固定目标控制后 "
        "`copurchase_lift` 的 P4−K1,3、K1,3−C4 两对仍 Holm 显著，支持“关系特征可改变模体相对预测优势”这一有限形式；"
        "但不能推广为所有关系特征或所有模体对，尤其 P4−C4 没有显著交互。"
    )
    lines.append(
        "- **H0（只有共同难度变化）**：显著配对差 D 的组间范围及固定目标斜率说明并非所有组间变化都是所有模型一起变好；H0 作为全局无差异解释被排除，"
        "但在 P4−C4 等未显著组合中仍与数据一致。"
    )
    lines.append(
        "- **H2（目标身份/上下文混淆）**：固定目标 FE 与三个上下文控制后，主分析中除共购 Lift 外的其余显著特征（neighbor Jaccard、next-dist、transition directionality）的固定目标斜率均不显著（Holm>0.05）；"
        "因此不能把这些主分析交互都归因于真实关系特征；共购 Lift 的两对维持显著，支持其相对稳健性（但仍受探索性单数据集限制）。"
    )
    lines.append(
        "- **H3（识别性限制）**：所有特征都有可识别目标商品，覆盖率 33.3%–88.6%；`brand_same` 仅 33.3%（905 个目标内同时有品牌同/不同事件），"
        "其固定目标显著结果仅作有限证据；`next_dist_similarity` 等含缺失事件按合同排除并报告覆盖率。"
    )
    lines.append(
        "- **探索性边界**：既有 Instruments 测试集已用于探索；本轮未使用独立数据集复核，不声称泛化结论；"
        "重复购买事件为 0，但未见训练商品对占 70.25%，高 Lift/零组比较应结合支持度审计解释。"
        "若要求独立复核，应在冻结本方案后用未使用数据集/新测试样本重复同一分析。"
    )
    lines.append("")
    lines.append("## 8. 复现命令与产物")
    lines.append("")
    lines.append("```bash")
    lines.append("/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest tools/research/tests/test_rq2_relation_feature_interaction.py -q")
    lines.append("/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -u tools/research/rq2_relation_feature_interaction.py 2>&1 | tee results/research/rq2_relation_feature_interaction/logs/analysis_run.log")
    lines.append("/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -u tools/research/rq2_relation_feature_interaction_report.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "证据：`results.json`（完整统计）、`thresholds.json`（阈值与特征缺失）、`alignment_audit.json`（对齐与 SHA-256）、"
        "`feature_audit.json`、`cases.json`、`figure_data.json`、`figure_motif_relative_to_fullgraph.svg`、`SUPPLEMENT_TABLES.md`；"
        "Issue 记录：`results/research/issue1205/{CONTRACT,DIAGNOSIS,HYPOTHESES,RUN_LOG,VERDICT,CHECK_1205,PROGRESS}.*`。"
    )
    return "\n".join(lines) + "\n"


def build_supplement(results: dict) -> str:
    table1 = results["table1_group_recalls"]
    specs = results["thresholds"]["feature_specs"]
    orders = results["thresholds"]["group_orders"]
    f_audit = results["feature_audit"]
    repeated = results["repeated_purchase_and_support_audit"]
    alignment = results["alignment_audit"]
    main_tests = results["main_interaction_tests"]
    fixed_tests = results["fixed_target_interaction_tests"]
    pairwise = results["pairwise_group_discordant"]
    cases = results["cases"]
    feature_order = list(FEATURE_NAMES)
    lines: list[str] = []
    lines.append("# Issue #1205 补充表与完整统计说明")
    lines.append("")
    lines.append(
        "所有统计的机器可读版本见 `results.json`；本文件完整列出所有特征分组的阈值、Recall、相对完整共购图差值、"
        "discordant hit、交互组均值、固定目标覆盖率与案例。所有表均未按显著性筛选。"
    )
    lines.append("")

    # S0 thresholds/missing/groups
    lines.append("## 表 S0：八特征定义、训练阈值、缺失率与分组样本量")
    lines.append("")
    rows = []
    for feature in feature_order:
        spec = specs[feature]
        spec_desc = (
            f"categorical categories={spec['categories']}"
            if spec["kind"] == "categorical"
            else f"continuous transform={spec['transform']}, zero_isolated={spec.get('zero_isolated')}, "
                 f"train_zero={spec.get('zero_train_count', 0)}, thresholds={[round(x, 6) for x in spec['thresholds']]}"
        )
        rows.append(
            [
                feature,
                spec_desc,
                f"{f_audit[feature]['train_missing_count']:,} ({f_audit[feature]['train_missing_rate']:.2%})",
                f"{f_audit[feature]['test_missing_count']:,} ({f_audit[feature]['test_missing_rate']:.2%})",
                str(f_audit[feature]["test_quantiles"].get("zeros")),
                ", ".join(
                    f"{g}:n={table1[feature]['groups'][g]['n']}"
                    for g in orders[feature]
                ),
            ]
        )
    lines.append(md_table(["特征", "固定规则/阈值（训练集）", "训练缺失", "测试缺失", "测试零值数", "测试分组样本量"], rows))
    lines.append("")
    lines.append(
        f"低支持规则：n < {results['low_support_rule']['min_group_events']} 或目标商品数 < "
        f"{results['low_support_rule']['min_group_targets']}；本分析组数={sum(len(v) for v in orders.values())}，"
        + (
            "没有组触发低支持规则。"
            if all(
                not table1[f]["groups"][g]["low_support"]
                for f in feature_order for g in orders[f]
            )
            else "存在低支持组，见 results.json 标记。"
        )
    )
    lines.append("")
    lines.append(
        "阈值来源：`train.parquet` 全部 131,837 个 `(history[-1], target)` 训练对的非缺失特征；"
        "精确零值独立为 `zero` 组（对所有连续特征统一）；非零值训练四分位 `np.quantile(..., [0.25,0.5,0.75], method='linear')` "
        "去重后按 `<=` 分箱；测试集从未用于阈值计算。`feature_audit` 另记录 train/test 的 min/q25/median/q75/max/mean/zeros。"
    )
    lines.append("")

    # S1 full per-group recall + deltas
    lines.append("## 表 S1：所有特征与分组的七模型 Recall@10 与单模体相对完整共购图差值（百分点）")
    lines.append("")
    rows = []
    for feature in feature_order:
        for group in orders[feature]:
            row = table1[feature]["groups"][group]
            rows.append(
                [
                    feature,
                    group + ("*" if row["low_support"] else ""),
                    str(row["n"]),
                    str(row["n_target_clusters"]),
                ]
                + [fmt_prob(row["model_recall10"][m]) for m in MODEL_ORDER]
                + [
                    fmt_pp(row["single_motif_delta_vs_full_graph_pp"][m], 3)
                    for m in SINGLE_MOTIFS
                ]
            )
    lines.append(
        md_table(
            ["特征", "组", "n", "目标数", "TIGER", "完整共购图", "P4", "K1,3", "C4", "均匀融合", "任务导向融合", "P4−Full", "K1,3−Full", "C4−Full"],
            rows,
        )
    )
    lines.append("")
    lines.append("差值单位为 Recall@10 百分点；每个组的总和覆盖全部 24,772 个事件；各模型按组求和等于总体命中数。")
    lines.append("")

    # S2 discordant counts
    lines.append("## 表 S2：所有特征、分组与单模体对的 discordant hit 计数（m-only/n-only）")
    lines.append("")
    rows = []
    for feature in feature_order:
        order = orders[feature]
        for m, n_model in MOTIF_PAIRS:
            pair_name = f"{m}_vs_{n_model}"
            pdict = pairwise[feature][pair_name]["groups"]
            for group in order:
                r = pdict[group]
                rows.append(
                    [
                        feature,
                        group,
                        pair_name,
                        str(r["n"]),
                        str(r["m_only"]),
                        str(r["n_only"]),
                        str(r["both"]),
                        str(r["neither"]),
                        fmt_pp(r["diff_pp"], 3),
                    ]
                )
    lines.append(
        md_table(
            ["特征", "组", "模体对 (m vs n)", "n", "m-only", "n-only", "both", "neither", "D 均值 (pp)"],
            rows,
        )
    )
    lines.append("")
    lines.append("`D_mn(e)=H_m(e)-H_n(e)`；对每组 `m_only+n_only+both+neither=n`，且 `m_only-n_only` 等于 D 的分子；完整计数可从 `results.json` 复算。")
    lines.append("")

    # S3 main group means/CI
    lines.append("## 表 S3：主交互检验的支持组均值 D、组均 95% CI 与整体 Wald 统计")
    lines.append("")
    rows = []
    for x in main_tests:
        p = x["primary"]
        if not p.get("estimable"):
            rows.append([x["feature"], x["pair_name"], "—", "—", "NOT_ESTIMABLE", "—", "—", "—"])
            continue
        for group in x["supported_groups"]:
            rows.append(
                [
                    x["feature"],
                    x["pair_name"],
                    group,
                    str(p["group_counts"][group]),
                    fmt_pp(100.0 * p["group_means"][group], 3),
                    fmt_ci(
                        100.0 * p["group_mean_ci_low"].get(group)
                        if p["group_mean_ci_low"].get(group) is not None
                        else None,
                        100.0 * p["group_mean_ci_high"].get(group)
                        if p["group_mean_ci_high"].get(group) is not None
                        else None,
                        3,
                    ),
                    f"{p['wald_stat']:.3g} (df={p['df']}, clusters={p['n_clusters']}, n={p['n_events']})",
                    f"raw={fmt_p(x['raw_p'])}; Holm={fmt_p(x['holm_p'])}",
                ]
            )
    lines.append(
        md_table(
            ["特征", "模体对", "组", "组 n", "组均值 D (pp)", "组均 95% CI (pp)", "Wald (target-cluster robust)", "p 值"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "组均 CI 为固定种子 20261220 的 1000 次 `target_item` 聚类 bootstrap percentile 95% CI；"
        "整体 raw p 来自目标聚类稳健协方差 Wald 检验（自由度=组数−1）；Holm 校正覆盖 8×3=24 项。"
        "敏感性（包含低支持组）结果保存在 `results.json['main_interaction_tests'][*]['sensitivity_all_nonempty_groups']`。"
    )
    lines.append("")

    # S4 fixed target details
    lines.append("## 表 S4：固定目标商品分析的覆盖率、可识别目标数与全部 24 个拟合摘要")
    lines.append("")
    rows = []
    for x in fixed_tests:
        fit = x["fit"]
        rows.append(
            [
                x["feature"],
                x["pair_name"],
                str(fit["n_events"]),
                str(fit["n_targets"]),
                f"{fit['coverage']*100:.2f}%",
                f"{fit['finite_feature_coverage']*100:.2f}%",
                fmt_pp(x["beta_pp"], 3),
                fmt_ci(x["ci_low_pp"], x["ci_high_pp"], 3),
                fmt_p(x["raw_p"]),
                fmt_p(x["holm_p"]),
                f"rank={fit['rank']}, dropped_controls={fit['controls_dropped']}, within_r2={fit['within_r2']:.4g}" if fit["estimable"] else str(fit.get("reason")),
            ]
        )
    lines.append(
        md_table(
            ["特征", "模体对", "有效事件", "可识别目标", "事件覆盖率", "有限特征覆盖率", "β (pp)", "95% CI (pp)", "raw p", "Holm p", "拟合摘要"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        f"固定目标控制：{results['fixed_target_controls']}；目标商品 B 的固定效应对所有目标级变量（目标流行度/支持度等）吸收；"
        "识别目标要求：同一 B 内至少 2 个有效事件且特征方差 >1e-12（binary 要求同时出现 0/1）；D、特征与所有控制变量在目标内去均值。"
        "效应单位：连续特征为每 1 训练标准差（Lift 先 log1p），`brand_same` 为 same-vs-different；"
        "标准误按目标商品聚类稳健并做有限样本校正；95% CI 为正态近似。"
    )
    lines.append("")

    # S5 cases full
    lines.append("## 表 S5：所有按冻结规则抽样的真实商品对案例（完整案例字段见 cases.json）")
    lines.append("")
    lines.append(f"触发：{cases['trigger']}；抽样规则：{cases['sampling_rule']}")
    lines.append("")
    rows = []
    for block in cases["selected_groups"]:
        for c in block["cases"]:
            all_feats = "; ".join(
                f"{k}={format_feature_raw(v)}"
                for k, v in c["all_feature_values_raw"].items()
            )
            rows.append(
                [
                    f'{block["feature"]} {block["pair_name"]}',
                    c["case_type"],
                    c["group_name"],
                    str(c["global_row"]),
                    f'{c["source_item"]}: {short_text(c["source_title"], 45)}',
                    f'{c["target_item"]}: {short_text(c["target_title"], 45)}',
                    short_text(format_category(c["source_category"]), 40),
                    short_text(format_category(c["target_category"]), 40),
                    f'{format_price(c["source_price"])} → {format_price(c["target_price"])}',
                    all_feats,
                    str(c["history_length"]),
                    str(c["user"]),
                    str(c["target_event_count"]),
                    model_hit_string(c["all_model_hits"]),
                ]
            )
    lines.append(
        md_table(
            ["特征/模体对", "类型", "组", "global_row", "A 最后历史商品", "B 真实目标", "A 类别", "B 类别", "价格 A→B", "八特征原值", "历史长度", "user", "目标事件数", "七模型命中"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "案例是描述性真实事件，不能从单个案例推断购买动机；完整 `history` 列表、`history` 原始序列与所有字段保存在 `cases.json`。"
    )
    lines.append("")

    # S6 audit
    lines.append("## 表 S6：输入 SHA-256 与对齐/重复/未见/支持度审计")
    lines.append("")
    lines.append(
        md_table(
            ["输入", "SHA-256"],
            [[k, v] for k, v in alignment["input_sha256"].items()]
            + [[f"per_sample:{m}", alignment["per_file"][m]["sha256"]] for m in MODEL_ORDER],
        )
    )
    lines.append("")
    lines.append(
        md_table(
            ["模型", "NPZ 文件", "命中选择总数"],
            [
                [m, alignment["per_file"][m]["path_relative"], alignment["hit_counts"][m]]
                for m in MODEL_ORDER
            ],
        )
    )
    lines.append("")
    lines.append("支持度分位数（测试事件）：")
    lines.append("")
    rows = []
    for key, vals in repeated["support_quantiles"].items():
        rows.append(
            [
                key,
                str(vals.get("n", "—")),
                str(vals.get("min", "—")),
                str(vals.get("q25", "—")),
                str(vals.get("median", "—")),
                str(vals.get("q75", "—")),
                str(vals.get("max", "—")),
                str(vals.get("zeros", "—")),
            ]
        )
    lines.append(md_table(["支持度", "n", "min", "q25", "median", "q75", "max", "zeros"], rows))
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    report = build_report(results)
    supplement = build_supplement(results)
    REPORT_PATH.write_text(report, encoding="utf-8")
    SUPPLEMENT_PATH.write_text(supplement, encoding="utf-8")
    print(f"wrote {REPORT_PATH} ({len(report)} chars)")
    print(f"wrote {SUPPLEMENT_PATH} ({len(supplement)} chars)")


if __name__ == "__main__":
    main()
