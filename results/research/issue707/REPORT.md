# Issue #707 — DRQ 终点 checkpoint 保存拟合后的残差码本

## 结论

`ALIGNED`。旧终点入口先复制 `state_dict`，随后才调用 `residual_kmeans_refit` 原地替换码本；checkpoint 因而保存拟合前质心，而导出 SID 使用拟合后内存模型。修复把离线拟合放在唯一终点状态快照之前，checkpoint 与 SID 共享同一次拟合的编码器和码本。新增的终点 helper 已从实际入口调用；reload 与独立递归 K-Means 参考均精确复现导出的三码与完整 SID。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq` |
| 修复提交 | `c8bc2dd6adb9545d2e7a574ff2317dd17ead4017` |
| 基提交 | `5ef715bf2775a6be6b9692e0354ba3d1a7188a52` |
| `source_digest` | `0277dd1fbbbaff8f92a361fd1e124d5e5eeb4c3d8755e0a8ac0a2b489a657158` |
| 配置 | 内嵌于 `train_rqvae.py:74–95`；无独立 JSON |
| 参考 | arXiv:2606.01844v1 §4：连续 VAE 训练后冻结编码器，逐层残差 K-Means；checkpoint 必须复现导出 SID |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/alignment/c8bc2dd6adb9__noconfig__issue707.json` |

## 偏差与修复

- 旧顺序：`final_state = clone(state_dict)` → `residual_kmeans_refit` → 保存旧 `final_state` → 用已更新码本导出 SID。
- 反例（32 个 8 维商品、三层 4 码字、seed 42）：旧 checkpoint 的三层码本与拟合后内存码本不同，拟合前后最大差 **2.609**；32/32 个原始三码发生变化。
- 修复：抽出 `save_final_checkpoint_and_export`，先执行唯一一次 `residual_kmeans_refit`，再快照并保存同一份编码器/码本，再从该模型导出 `sids_for_hgrec.npy` 与 `item_sids.json`。主入口只调用该 helper。

## 对齐行为

| 行为 | 结果 |
|---|---|
| 终点 checkpoint vs 拟合后内存码本 | 三层最大误差 **0** |
| checkpoint vs 独立逐层 sklearn KMeans 参考 | 三层最大误差 **0** |
| checkpoint reload 的逐层硬索引 / 原始三码 | 与导出逐项一致 |
| 完整 SID（含碰撞扩展） / JSON | 与 NPY 及 JSON 逐项一致 |
| 拟合前后原始三码 | 32/32 不同（反例确实触发） |
| 拟合前后 encoder 参数 | 逐项相同 |
| 连续阶段 | `decoder(encoder(x))` 误差 **0**；encoder 梯度 0.5104、decoder 1.1551；RQ 梯度泄漏 **False** |
| overlap / K_eff | O_π 误差 **9.27e−10**；K_eff 误差 **0** |
| 候选树全量测试 | **4 passed** |
| 隔离 diff | 仅 `train_rqvae.py` 与新增 `tests/test_drq_checkpoint_binding.py` |

新增测试修复前红：checkpoint 第一层码本为拟合前值；修复后绿。测试同时用独立递归 KMeans 参考、reload 和完整 SID 对照。

## 回归与边界

- #659 的连续 VAE 分离保持：encoder/decoder 有梯度，RQ/STE/承诺损失无梯度；overlap 与 K_eff 公式保持。
- 未改论文的逐层残差拟合、层数、码本宽度、seed 或连续损失；未启动完整 Stage2/Stage3。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应为 `ALIGNED (10/10)`；DRQ 当前证据即上表 JSON。
- 既有实验数字绑定修复前源码，只作 `experiment_records`。
