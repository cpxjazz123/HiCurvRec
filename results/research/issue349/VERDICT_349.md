# Issue #349 — verdict

| # | 要求 | 实际值 | 证据 | 判定 |
|---|---|---|---|---|
| C1 | 唯一机制：CN>100 门控的 #342 中点 Huber，其余不变 | 仅新增 `midgate.py` 与 trainer 4 处接线；行为监督/量化/Sinkhorn 不变 | `model` diff、`midgate.py` | PASS |
| C2 | 手算：100/101 边界、锚点映射、空批、零系数、梯度≤10% | 5 个机制测试全过；100 排除、101 通过；零系数无操作；cap 生效 | `tests/test_midgate.py`、`ACTIVATION_349.json` | PASS |
| C3 | Stage2 1000 epoch, seed 42, 单卡全局 4096 | 完成，墙钟约 2 分钟 | run `stage2_a4685fa0…` | PASS |
| C4 | 闸门 collision < 0.40 | 0.0462（quant 0.0405, rank 6.44） | `sid_quality` | PASS |
| C5 | 重载激活、哈希、占用、碰撞、P/N/C、留出对齐 | 756 锚点 / 45,360 四元组（CN 101–241）；`tokens_match=true`；占用 203/254/256；P/N 0.1455/0.00676；留出对齐 r=0.073 | `ACTIVATION_349.json`、`stage2_metrics/14dcab7c….json` | PASS（激活弱） |
| C6 | Stage3 冻结协议、复现基线 | 150 epoch，R@10 0.103141；基线 0.103585 复现一致 | `test_final.json`、`ANALYSIS_349.json` | PASS |
| C7 | 配对 R@10 提升，CI 下界 >0 | Δ = −0.000444，CI [−0.003473, +0.002705] | `ANALYSIS_349.json` | **FAIL** |
| C8 | >100 档净增且其余三档净≥0 | >100 净 −12（43/55）；6-20 −9；21-100 −2；1-5 **+13**（CI 含 0） | `ANALYSIS_349.json` | **FAIL** |
| C9 | 逐步 beam 分档 | `decode_trace.npz`（零失配）；分档 L1/L2/L3 记录于 `ANALYSIS_349.json` | trace | PASS |

## 根因与知识增量
- H1（门控样本集合能释放 >100 档收益）**REFUTED**：>100 档净命中 −12，整体 −11，CI 跨 0 偏负。
- H2（10% 梯度上限是瓶颈）**SUPPORTED（弱信号）**：留出四元组上最终编码器与图测地目标的标准化相关仅 0.073，
  且一步辅助梯度原始比值 168 被压缩到 10% 以内 —— 监督几乎没进入表示。
- 唯一正向是 1–5 档 +13（CI 含 0），与"低共同邻居对受中点监督影响更大"的方向相反于原假设。
- 结论：中点偏差监督在冻结预算下对 SID 无下游收益；下一轮若继续该方向，应先检验上限/尺度假设（H2），
  而不是再改采样门控（H1 已被否定）。

## 关闭检查（CLAUDE.md 6.4）
1. 生产代码已实现：是（`midgate.py`、trainer 接线）。2. 测试已执行：是（5 个机制测试、smoke、闸门）。
3. 训练已完成：是（run `stage2_a4685fa0…`、Stage3 generation `Nov-30-2026_20-38-19`）。
4. Infra 边界：遵守（FROZEN；未改 `tools/`、`assets/`、基线）。5. 无剩余可执行任务：是。
归档：`r2:genrec/139/`（42 文件 + recall 块 23 键）。
