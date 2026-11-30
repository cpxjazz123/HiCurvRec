# Issue #348 — 冻结的验收清单与口径（2026-11-30）

正文 sha256: 5eaf2dc25260baeb  标题: "Analysis: test whether training next-item context explains the dcb68899 L1 beam advantage"

## INFRA_MODE
Issue 未出现"允许新建/修复公共 Infra"的授权句，且明确"此 Issue 仅分析现有产物，无需新训练" → **FROZEN**。
本轮不修改任何机制代码、不训练；只新增 `results/research/issue348/` 下的分析脚本与证据。

## 是否需要训练
**否**。验收指标（L1 支持质量、分组、bootstrap CI）全部可以由归档 SID、Stage3 trace/predictions 与 train.parquet 复算，
依据 Issue 正文"此 Issue 仅分析现有产物，无需新训练或改动现有机制实验"。

## C1..C8
| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | SID / checkpoint / trace 哈希核验，按全局测试行身份对齐 | 24,772 行，两臂 SID 分别为 a4aae887…（dcb）与 c2421a21…（base） | `_runs/stage2_dcb688995daf439fa1d4dbf6e7784253`、`_runs/stage2_d53fd9d9f0424bf7aa96268ca69b4f39`、Stage3 generations `Nov-29-2026_19-23-18` / `Nov-29-2026_17-30-44` | 本脚本 |
| C2 | 正确 L1 在 beam（51.1% vs 44.1%）、R@10 汇总复现 | 与 test_final/trace 一致 | decode_trace.npz | 从 trace 重算 |
| C3 | 每行训练后续分布：有序 2 后缀，support≥20；不足回退 1 后缀 support≥20；仍不足则无支持并单列 | 覆盖与回退分层报告 | train.parquet（仅训练事件） | 本脚本 |
| C4 | 正确 L1 的概率质量、最高错误 L1 质量、正确 L1 名次（两臂） | 逐行配对 | 同一训练分布投影到两套 SID | 本脚本 |
| C5 | 分组：两边入围 / 仅 dcb / 仅 base / 均掉队；核心对比"仅 dcb"与"仅 base"逐行质量变化 | 报告样本数与用户聚类 bootstrap 95% CI（2000 次，seed 42） | trace + 质量 | 本脚本 |
| C6 | 控制全局 L1 流行度、桶大小、目标频次、后缀支持；流行度调整后的支持度与分层 | 分位分层报告 | 同上 | 本脚本 |
| C7 | 排除真实目标商品本身后的诊断 | 与主结果并列 | 同上 | 本脚本 |
| C8 | 结论、覆盖与不确定性、匿名代表样例 | 定性 + 数字 | 全部上述 | `REPORT_348.md` |

## 本轮机制修改范围
空（纯分析）。不触发任何计算证据失效；不重跑训练/历史测试。
