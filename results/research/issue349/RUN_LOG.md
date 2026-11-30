# Issue #349 — 冻结的验收清单、口径与判定（2026-11-30）

- Issue: #349 "Stage2–Stage3: gate midpoint supervision by triangle common-neighbor count"
- 正文 sha256: (见下)
- INFRA_MODE: **FROZEN**（正文无 Nnew/修复 Infra 授权句；只允许改候选机制与机制专属测试）。
- 是否需要训练: **是**——验收指标 `test_R@10` 配对提升只能由新 Stage2/Stage3 权重产生。
- 本轮机制修改范围: 候选树 `stage2_RQ-VAE/TIGER_2018_midgate_rq`（新增门控中点辅助损失与机制测试）；
  `results/research/issue349/`（构建脚本、证据）。不改 `tools/`、`assets/`、baseline。

## C1..C9
| # | 判据 | 阈值/口径 | 数据 | 证据 |
|---|---|---|---|---|
| C1 | 唯一机制：冻结 beh_rq/dcb68899 基线上仅加"共同邻居>100 门控的 #342 中点 Huber 辅助损失"，行为监督与其余全部不变 | 代码 diff 仅新增辅损及其门控 | `TIGER_2018_midgate_rq` | 源码 + 测试 |
| C2 | 训练前手算核验：共同邻居 100/101 边界、锚点映射、空批、零系数、辅助梯度≤10% | 100 排除 / 101 通过；空批返回 0；梯度比 ≤0.1 | 机制测试 | `tests/test_midgate.py` |
| C3 | Stage2 1000 epoch、seed 42、单卡（全局 batch 4096） | 契约 | run 目录 | `training_metrics.jsonl` |
| C4 | SID 准入：三码碰撞 < 0.40 | §89 | item_sids | `sid_quality` |
| C5 | 训练后重载 checkpoint，核验门控与激活、SID 哈希、码本占用、碰撞、P/N/C、留出四元组量化前后对齐 | 只读 | checkpoint | `MIDGATE_349.json` |
| C6 | Stage3 冻结协议 150 epoch，全局测试行对齐复现基线全量 R@10 | 24,772 行 | test_final | trace 重算 |
| C7 | 主验收：整体配对 R@10 提升，用户聚类 bootstrap 95% CI 下界 > 0 | CI 下界>0 | 全局行 | `ANALYSIS_349.json` |
| C8 | 四档 1–5 / 6–20 / 21–100 / >100 各档：样本、仅候选、仅基线、净命中、差值、区间；目标：>100 净增且其余三档净≥0 | 分档 | 三角形样本 | 同上 |
| C9 | 逐步 beam 分档：正确 L1 入围、共同 L1 后 L2/L3 存活、首次掉队、完整 SID；分开报告实现/激活/下游 | 只读 | decode_trace | 同上 |

## Stage3 — TIGER_2018_midgate_rq (2026-11-30)

- Frozen protocol 150 epochs, single card, NO_EVAL, final test only; wall 1195 s.
- `test_final.json`: n_eval 24,772, R@5 0.084450, **R@10 0.103141**, NDCG@10 0.077327; SID sha `14dcab7c…`.
- Baseline (dcb68899 generation Nov-29-2026_19-23-18): R@10 0.103585. Raw difference ≈ -0.00044.
