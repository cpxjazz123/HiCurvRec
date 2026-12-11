# Issue #733 — GRIT-VQ 对齐版 Stage2 记录

## 固定身份

- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq`
- 候选提交：`4e84df58a52b9340193cf7f5a8b1689adcc5f3e8`
- 候选树 digest：`a45a423ffe1b21d6c4a41ad3c58b710771b129aedc8cdfa46a57ac11a716f753`
- 配置 SHA-256：`89025595906aa434821729af0da39e155bbdaa17894ed1500bb43d71cc0c1daf`
- 论文：GRIT-VQ arXiv:2602.01140 §4.1–4.3 式 (2)、附录 A.3

## 运行

| 项 | 值 |
|---|---|
| run ID | `stage2_23ec79cc330d43f0b677117d7e6df49e` |
| 实际运行快照 digest | `85d2b23b681d4f11e193ede6dbd9d75ab5eb08fb81b3de685d4ca6cc1e2bc0a3` |
| 协议 | single-gpu，world 1，batch 4096/步（global 4096），1000 epochs，seed 42 |
| 训练时长 | 99.16 s（metrics `train_end`） |
| 退出码 | 0 |
| smoke | PASS（`entry` 1 epoch；`behavior_graph` NOT_APPLICABLE） |

## 产物

| 项 | 值 |
|---|---|
| checkpoint | `…/result/rqvae_best.pth`，SHA-256 `d938c89e7fdb8ac78f318089f07f233220be5a4ddf16b946f5fac3f1ef8aab12` |
| item_sids.json | `…/result/item_sids.json`，SHA-256 `e707730727e9a177cb7618db5b0e539206214c956b903cd45fca20812249433e` |
| 行宽 / 商品 | 4 / 9,922 |
| 完整 SID 唯一 | 9,922 |
| 训练终点 raw collision | 0.7956057246522878（raw unique 2,028） |
| 三码唯一 / L3 collision | 2,026 / **0.7958072969159444** |
| 逐层占用（前三码） | **57 / 60 / 194**（每层 256 码） |
| L1 Hard ER | 3.378131844438879 |
| L1 正/负前缀命中 | 0.0912724043274665 / 0.027018603337735387 |
| 不同 L2 前缀 | 769 |
| L3 refinement gain | 1.5174361421547626 bits |
| 有效验证行 | 见 `stage2_metrics` 记录 |

## 独立重载一致性

- 框架 `export_manifest.json`：`tokens_match=true`，`same_l1=1.0`，`same_l3=1.0`，`differing_items=0`；trainer 原表与 checkpoint 重导出相差 256 行，已保留 `item_sids.trainer.json` 并由 checkpoint 表替代。
- 独立只读复核：`export_manifest_recheck.json` 同样得到 `same_l1=1.0`、`same_l3=1.0`、`differing_items=0`、`original_differing_items=0`，SID/checkpoint SHA 与上表一致。
- `archive_binding.json` 由 `tools.stage2_runtime.archive_audit.create_binding` 生成并通过 `validate_binding`，绑定 run ID 与运行源码快照。

## SID 闸门诊断（§89）

- collision `0.7958073` ≥ 0.40，按 Issue #733 的越闸流程以 `--waive-collision` 记录，Stage3 结果标记 `collision_gate_waived=true`。
- quantisation error `2.088`（越上限，告警）；effective rank `2.0655`（低于 8.0）。
- 与旧快照 `stage2_3c4f4758`（pre-#661 源码，collision `0.1061`）不同：本次是首次用对齐后的集成变换 + 单卡分块加权跑满 1000 epoch，实测发生明显码本收缩；按 §19g 不调参、不重跑。

## 证据

- 分层指标（§63，Stage3 前生成）：`results/stage2_RQ-VAE/TIGER_2018_grit3_rq/stage2_metrics/e707730727e9a177cb7618db5b0e539206214c956b903cd45fca20812249433e.json`
- 生成脚本：`results/research/issue733/stage2_metrics.py`
- SID 闸门：`results/research/issue733/sid_quality.json`
- 重载复核：`results/research/issue733/export_manifest_recheck.json`
- 训练日志：`…/result/logs/`
