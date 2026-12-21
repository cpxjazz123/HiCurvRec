# Issue #1206 VERDICT

## 结论摘要

- `INFRA_MODE=FROZEN`；本轮最初仅训练四个新增组 `G1_uniform`、`G1`、`G2`、`G1_G2` 的 Stage4 T5（150 epochs, beam=20, 确定性, 动态词表）。Owner 后续明确要求为 `G_full`、`G` 也补跑原生动态词表 Stage4 T5；两组均已完成，Stage2 targets 与 Stage3 SIDs 全部复用，未重训任何 Stage2/Stage3。`G_uniform` 既有 791/790 结果恰等于其原生动态词表，复用既有正式结果。
- 当前主表全部 7 组均为原生动态词表：`G_full` 790/789；`G_uniform` 791/790（复用）；`G` 784/783；`G1_uniform` 793/792；`G1` 782/781；`G2` 791/790；`G1_G2` 786/785。此前固定 791/793 词表结果只保留为历史参考。
- 7 组最终 R@10：`G_uniform`=0.101122 > `G_full`=0.096641 > `G`=0.096359 > `G2`=0.095148 > `G1_G2`=0.094421 > `G1_uniform`=0.094219 > `G1`=0.094017。
- 同协议动态词表下，`G_uniform vs G_full` ΔR@10=+0.4481 pp（p=0.000298，显著）；`G_uniform vs G` ΔR@10=+0.4763 pp（p=8.28e-05，显著）；`G vs G_full` ΔR@10=-0.0283 pp（p=0.843，不显著）。四个新组均低于三个原生对照；`G2` 新组内最高，仍低于 `G_uniform` 0.5974 pp（p=5.88e-07）。
- 机制 A（投影后逐视图归一化）与机制 B（alpha=0.5 残差式自适应）在本轮冻结协议下未改善最终 T5 推荐性能；`G1 vs G1_uniform`、`G1_G2 vs G1/G2` 差异不显著。所有负面结果保留，未调参重训。
- Stage5 验证配对 top10 对 `G1_uniform/G1/G2 vs G_uniform` 显示显著正信号，但最终 T5 R@10 均显著下降；报告已明确区分结构/验证信号与最终推荐结果。

## 验收逐条对账

| 条目 | Issue / owner 要求 | 实际值 / 证据 | 判定 |
|---|---|---|---|
| 训练范围 | 四个新组 + owner 追加 `G_full`、`G` 原生动态词表 Stage4；不重训 Stage2/Stage3 | 四个新组及 `G_full`、`G` 的 Stage4 全部完成；`G_uniform` 复用既有原生结果；无任何 Stage2/Stage3 重训；旧固定词表结果仅历史保留。报告 §4、`stage4_results.json` | PASS |
| 动态词表 | 每组按自身 SID 派生 vocab/EOS，禁止截断/统一扩大 | 7 组配置：G_full 790/789、G_uniform 791/790、G 784/783、G1_uniform 793/792、G1 782/781、G2 791/790、G1_G2 786/785；`test_final.json` 与原生动态布局一致；`dynamic_layout_test.txt` 1 passed | PASS |
| Stage2 target 与可复现性 | 复用四组已完成 target，`verify_repeat=true` 位重复 | `results/research/issue1206/target_generation_summary.json`；四组目标 hash/digest/arrays 两独立进程逐位相同 | PASS |
| Stage3 SID 与 Section-63 指标 | 复用已完成 SID；Stage4 前持久化分层指标 | `results/research/issue1206/stage3_sid_summary.json`（SID sha256、碰撞、L1/L2/L3、prefix sharing），早于 Stage4 结果读取 | PASS |
| 实现与测试 | 机制、mask/零向量/权重/范数/梯度/alpha 端点/固定等权无梯度/确定性回归 | `tdd_green.txt` 10 passed；`stage5_suite.txt` 32 passed；四棵树 `tree_G*.txt` 各 18 passed；`full_view_equivalence.json` max_abs_diff=1.19e-7, mean_cosine=1.0, valid_rows=9885 | PASS |
| 结构目标与融合诊断 | 训练/独立验证关系保真度、effective rank、attention、有效权重、范数/贡献/屏蔽、投影矩阵范数 | `structure_sid_fusion_diagnostics.json`；`REPORT.md` §1–§2（旧对照缺失 per-item 明细标 N/A；新四组完整） | PASS |
| SID 诊断 | 每层占用、prefix sharing、碰撞、分层关系保留、量化前后保真 | `stage3_sid_summary.json`、`structure_sid_fusion_diagnostics.json`、`REPORT.md` §3 | PASS |
| 推荐结果与配对检验 | R@5/R@10/N@5/N@10/hits、逐样本数组、McNemar、bootstrap CI；7 组同一原生动态协议 | `REPORT.md` §4；`per_sample/*.npz`（7 个，24,772 样本；G_full/G 为新的原生动态预测，G_uniform 复用既有原生预测）；`stage4_results.json`；`per_sample_summary.json` | PASS |
| 负面结果与解释 | 保留负结果、区分结构信号与最终推荐、不调参重训 | `REPORT.md` §7；四组均未超过任何原生对照；无调参/重训追加 | PASS |
| 机器可读汇总与证据路径 | `results/research/rq2_continuous_fusion/REPORT.md` + 汇总 | `REPORT.md` sha256 `b079f41102000053d0b709b75f473852885ea4fdf02f3f34420d0c5fbd254e26`；`RESULTS.json` sha256 `cea32b2729f2f53877898fd85307a67687fcb82638ff05e4eead806c0437b892` | PASS |

## 关键数值证据（全部原生动态词表）

| 组 | vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits | test_final sha256(prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| G_uniform | 791/790 | 0.0815 | 0.1011 | 0.0682 | 0.0746 | 2505 | fc01b283 |
| G_full | 790/789 | 0.0771 | 0.0966 | 0.0642 | 0.0705 | 2394 | 818d7b42 |
| G | 784/783 | 0.0774 | 0.0964 | 0.0660 | 0.0721 | 2387 | fbf441aa |
| G1_uniform | 793/792 | 0.0759 | 0.0942 | 0.0628 | 0.0687 | 2334 | bebc1ef2 |
| G1 | 782/781 | 0.0754 | 0.0940 | 0.0633 | 0.0693 | 2329 | 572de045 |
| G2 | 791/790 | 0.0756 | 0.0951 | 0.0644 | 0.0707 | 2357 | 18d457aa |
| G1_G2 | 786/785 | 0.0761 | 0.0944 | 0.0628 | 0.0687 | 2339 | 5a32e629 |

- 原生动态对照新结果：`G_full` test_final `results/stage3_T5Train/TIGER_2018_motifgraphsid_G_full_rq/logs/Amazon_2018_Instruments/Dec-22-2026_01-17-19/test_final.json`；`G` test_final `results/stage3_T5Train/TIGER_2018_motifgraphsid_G_continuous_rq/logs/Amazon_2018_Instruments/Dec-22-2026_01-37-27/test_final.json`。
- 所有 7 组逐样本 hit 数组在 `results/research/rq2_continuous_fusion/per_sample/`；`per_sample_summary.json` sha256 `cd586e0bf2db27361e582c70bddffb0877361c51e86c0a171260ddf8d000f2c8`。

## 关闭前强制检查（§6.4）

1. **所有生产代码是否已经实现？** 是。Stage5 融合机制与四棵候选树已实现并锁定；证据：`target_generation_summary.json`、四棵树测试日志、`tdd_green.txt`。
2. **所有必要测试是否实际执行？** 是。TDD 10 passed；Stage2 target runtime 32 passed；四棵树各 18 passed；动态词表 1 passed；均有退出码 0 与日志。
3. **所有规定的训练是否已经完成？** 是。四个新增组及 owner 追加的 `G_full`、`G` 原生动态词表 Stage4 150 epochs 全部完成并生成 `test_final.json`；未重训任何 Stage2/Stage3。
4. **Infra 边界是否遵守？** 是（`FROZEN`）。`INFRA_CLOSE_CHECK.txt` 显示 104/105 个公共文件 hash 不变；唯一变化为 `CLAUDE.md`，来自 owner 明确的动态词表本地规则更新（commit `5decd1de0`，规则写入 §19a/106），训练运行时、Stage3/Stage4 入口和资产均未改。
5. **是否仍有可执行的未完成任务？** 否。7 组原生动态 Stage4、逐样本命中数组、Stage5 诊断、统一报告和机器可读汇总均完成。

## 前提、限制与知识增量

- 动态词表改变不同组的 T5 embedding 表形状与初始化参数数，不能声称 7 组 T5 参数形状完全相同。
- 原生动态词表对照 `G_full`=0.096641、`G`=0.096359 明显低于此前固定 791/790 参考结果（0.099992、0.097207），同时 `G_uniform` 0.101122；说明统一固定词表确实改变了 T5 相对表现，原生动态主表中的控制排名仍为 `G_uniform` > `G_full` > `G`。
- Stage5 validation paired 的结构/验证层正信号未转化为最终 T5 R@10 提升，说明验证层结构关系指标与离散 SID/T5 推荐结果之间存在未对齐环节。
- 本轮排除了“投影后归一化或 alpha=0.5 残差式自适应即可直接提升最终推荐”的假设；未根据 test 结果继续调参或挑选最好组重训。
