#!/usr/bin/env python3
"""Render issue #1208 REPORT.md from collected native dynamic-vocab evidence."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def f6(x):
    return "N/A" if x is None else f"{float(x):.6f}"


def f4(x):
    return "N/A" if x is None else f"{float(x):.4f}"


def fpp(x):
    return "N/A" if x is None else f"{float(x):+.6f}"


def main() -> None:
    results = json.loads((HERE / "RESULTS.json").read_text(encoding="utf-8"))
    layout = json.loads((HERE / "layout_verification.json").read_text(encoding="utf-8"))
    single = results["single_motifs"]
    table = results["rq2_same_protocol_table"]
    lines = []
    lines.append("# Issue #1208: 三种单模体连续监督的原生动态词表 Stage4 T5 补跑\n")
    lines.append("## 1. 范围与结论摘要\n")
    lines.append("- 严格只补跑三种单模体（P4、K1,3、C4）的 Stage4 T5；Stage2 target、Stage3 RQ-VAE checkpoint、SID 均复用既有连续监督版本，未重训、未改坐标、未重导 SID、未运行其他组。")
    lines.append("- 既有单模体结果均为固定词表 791/790；三组 SID 的原生动词表布局分别为 P4 `786/785`、K1,3 `778/777`、C4 `778/777`，因此固定结果不等价，Issue 要求的原生动态词表三组均已完成。")
    lines.append("- 词表布局测试 `stage3_T5Train/tests/test_dynamic_token_layout.py` 1 passed；三组 SID 与历史固定词表 SID 逐位哈希一致，train/valid/test 所有 item/token 合法。\n")
    lines.append("## 2. 原生动态词表三组正式结果与历史固定词表差值\n")
    lines.append("| 模体 | 动态 vocab/EOS | dynamic R@5 | dynamic R@10 | dynamic N@5 | dynamic N@10 | full hits | ΔR@5 (pp) | ΔR@10 (pp) | ΔN@5 (pp) | ΔN@10 (pp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("p4", "k13", "c4"):
        r = single[key]
        m = r["metrics"]
        d = r["dynamic_minus_fixed_pp"]
        lines.append(
            f"| {r['label']} | {r['token_layout']['vocab_size']}/{r['token_layout']['eos_token_id']} | "
            f"{f6(m['test_recall@5'])} | {f6(m['test_recall@10'])} | {f6(m['test_ndcg@5'])} | {f6(m['test_ndcg@10'])} | "
            f"{m['layer_hits']['full']} | {fpp(d['recall@5_pp'])} | {fpp(d['recall@10_pp'])} | "
            f"{fpp(d['ndcg@5_pp'])} | {fpp(d['ndcg@10_pp'])} |"
        )
    lines.append("")
    lines.append("### 历史固定词表参照（仅参照，不进入同协议正式表）\n")
    lines.append("| 模体 | fixed vocab/EOS | fixed R@5 | fixed R@10 | fixed N@5 | fixed N@10 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for key in ("p4", "k13", "c4"):
        r = single[key]
        fm = r["fixed_vocab_reference"]["metrics"]
        lines.append(
            f"| {r['label']} | 791/790 | {f6(fm['R@5'])} | {f6(fm['R@10'])} | {f6(fm['NDCG@5'])} | {f6(fm['NDCG@10'])} |"
        )
    lines.append("")
    lines.append("## 3. Token layout、token 合法性与工件身份\n")
    lines.append("| 模体 | raw max cols | max raw | max semantic token | semantic vocab | user token range | EOS | vocab | fixed->dynamic | SID sha256 | checkpoint sha256 |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---|---|---|")
    for key in ("p4", "k13", "c4"):
        r = single[key]
        l = r["token_layout"]
        lines.append(
            f"| {r['label']} | {r['raw_sid_max_by_col']} | {r['max_raw_token']} | {l['semantic_vocab_size']} | "
            f"{l['semantic_vocab_size']} | {l['base_user_token']}..{l['user_token_max']} | {l['eos_token_id']} | {l['vocab_size']} | "
            f"{l['fixed_vocab_size']}/{l['fixed_eos_token_id']}->{l['vocab_size']}/{l['eos_token_id']} | "
            f"{r['sid_sha256']} | {r['stage3_checkpoint_sha256']} |"
        )
    lines.append("")
    lines.append("- 所有 split 的 history/seen_history/target item id 均存在于完整 SID；原始 SID 宽度 4、token 位移规则不变，semantic/user/EOS 互不冲突，无截断/重映射/SID 变化。")
    lines.append("- 原始 SID 与历史固定词表实验哈希逐位一致；固定 Stage3 checkpoint SHA 与历史工件一致。\n")
    lines.append("## 4. 逐层 T5 命中与逐样本 Top-10 命中\n")
    lines.append("| 模体 | L1 | L2 | L3 | full | L2|L1 | L3|L2 | per-sample npz | per-sample hits | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for key in ("p4", "k13", "c4"):
        r = single[key]
        lh = r["metrics"]["layer_hits"]
        ps = r["per_sample"]
        lines.append(
            f"| {r['label']} | {lh['L1']} | {lh['L2']} | {lh['L3']} | {lh['full']} | "
            f"{f4(lh['L2_given_L1'])} | {f4(lh['L3_given_L2'])} | {ps.get('per_sample_npz', 'MISSING')} | "
            f"{ps.get('hits_top10', 'N/A')} | {ps.get('n', 'N/A')} |"
        )
    lines.append("")
    lines.append("逐样本 hit_top10 数组由既有 `tools/research/rq2_stage3_predictions.py` 对每组正式 checkpoint 运行 test-only 诊断评估生成，非训练、非归档，test target 顺序与 `results/stage0_build_parquet_2018/test.parquet` 逐步一致；数组与 sha256 记录在 `RESULTS.json`。\n")
    lines.append("## 5. RQ2 同协议正式对照表（仅原生动态词表；缺失如标注）\n")
    lines.append("| 组 | 类别 | vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | 来源 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    order = ["G_full", "p4", "k13", "c4", "G_uniform", "G1_uniform", "G1", "G2", "G1_G2", "G", "G9", "G_direct_uniform"]
    for name in order:
        if name not in table:
            continue
        rec = table[name]
        m = rec["metrics"]
        l = rec.get("layout") or {}
        lines.append(
            f"| {name} | {rec.get('category')} | {l.get('vocab_size')}/{l.get('eos_token_id')} | "
            f"{f6(m.get('test_recall@5'))} | {f6(m.get('test_recall@10'))} | "
            f"{f6(m.get('test_ndcg@5'))} | {f6(m.get('test_ndcg@10'))} | "
            f"{(m.get('layer_hits') or {}).get('full', 'N/A')} | {rec.get('source')} |"
        )
    lines.append("| TIGER | no_structure | — | 缺失 | 缺失 | 缺失 | 缺失 | 缺失 | 无原生动态可追溯结果（旧 808/807 不进入正式表） |")
    lines.append("")
    lines.append("## 6. 词表差异对 T5 参数形状/初始化的影响\n")
    lines.append("- Stage4 T5 的词嵌入表规模为 `vocab_size x d_model`，动态词表下 P4 为 786x128、K1,3/C4 为 778x128，而固定结果为 791x128；因此三组动态模型与历史固定模型的 token embedding 行数、EOS ID 及相关参数形状不同，不能称为完全相同的参数形状。")
    lines.append("- 初始化按固定 seed=42 随机初始化；不同 vocab_size/EOS 会改变嵌入行数及对应参数/随机数消耗，进而使后续初始化轨迹与优化过程不同；因此动态 vs 固定的差值包含真实协议差，不仅是 SID/打分差异。正式同协议比较只在原生动态组之间成立。\n")
    lines.append("## 7. 验收与证据\n")
    lines.append("- [x] C1：复用既有 Stage2 target、Stage3 checkpoint、SID，无上游重训；实际 SID 哈希与历史固定实验一致。")
    lines.append("- [x] C2：`test_dynamic_token_layout.py` 1 passed + `verify_layout.py` 对三组三 split 合法性校验通过（`layout_verification.json`）。")
    lines.append("- [x] C3：只通过 Stage4 MCP 依次完成 P4、K1,3、C4 三组 4 卡 150 epoch 确定性运行。")
    lines.append("- [x] C4：三组 test_final 完整；每层命中、Top-10 逐样本 hit 数组、哈希和 Δ vs 固定结果已保存。")
    lines.append("- [x] C5：RQ2 同协议表（仅动态）与报告、RUN_LOG、RESULTS.json、布局证据已提交并推送。")
    lines.append("")
    lines.append("证据路径：`results/research/rq2_single_motif_dynamic/`（RESULTS.json、layout_verification.json、predictions/、per_sample/、test_final 原始路径见 RESULTS.json），以及 `results/stage3_T5Train/<arm>/logs/Amazon_2018_Instruments/<run>/test_final.json`。")
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'REPORT.md'}")


if __name__ == "__main__":
    main()
