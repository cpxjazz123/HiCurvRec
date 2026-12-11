# Issue #684 — CoST 唯一三码对齐版完整 Stage2 + Stage3

## 固定身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq/` |
| 候选提交 | `9a6a261c08ec3cdc7721fd8760c7083a0928c00d` |
| 配置 SHA-256 | `df0b40f487b8f17813729f52429fe86f20f1846e81eee0e860f00d2539929295` |
| Stage2 run | `stage2_effad8aa939e42f587f5484c83f23ecb` |
| 最终 SID | `item_sids.json` SHA-256 `5932267fc2cb…`(框架从 checkpoint 重导出,Stage3 实际输入) |
| trainer 原始导出 | `item_sids.trainer.json` SHA-256 `4510d1a8…`(与最终表 177/9922 行不同,均为三码且唯一) |
| checkpoint | `rqvae_best.pth` SHA-256 `f8552390…` |
| 冻结 Stage3 trainer | 快照 `9956a50d` / SHA-256 `a0780aa6…`(实测一致) |

## Stage2

单卡、global batch 4096、1000/1000 epochs、seed 42,数据为冻结 Amazon-2018 Instruments。

| 项 | 值 |
|---|---|
| 导出宽度 | 3 |
| 三码唯一性 | 9922/9922 |
| 最终 collision | 0.0 |
| L1 distinct | 55(max usage 3848) |
| L2 distinct / prefix | 63 / 807 |
| L3 distinct / trigram | 64 / 9922 |
| L1 Hard ER | 4.00405 |
| L1 pos / neg prefix hit | 0.487997 / 0.262294 |
| L3 refinement gain | 5.03394 bits |
| Conditional G3 | 5.03394 bits |

分层记录:`results/stage2_RQ-VAE/TIGER_2018_cost3_rq/stage2_metrics/5932267f….json`(在 Stage3 前写入)。

## Stage3

generation `Dec-06-2026_04-41-45`;冻结快照完整树,world_size 1、train batch 4096、infer 512、150/150 epochs、seed 42、beam 20。

| 指标 | 值 |
|---|---|
| n_eval | 24772 |
| test_R@5 | 0.07795091232036169 |
| **test_R@10** | **0.09216050379460682** |
| test_NDCG@5 | 0.06855027827406275 |
| test_NDCG@10 | 0.07311729151080285 |

R@10 `0.092161 > 0.065` 采纳线,低于冻结基线 `0.1036`。

## 归档与基础设施说明

- decode trace 重放 `rank_mismatches=0`,R@10 复现一致。
- R2 六件套:**r2:genrec/368/**(源码树、item_sids.json、rqvae_best.pth、recall.json、decode_trace.npz、decode_trace_table.csv);台账 `r2_ledger.json`。
- 本次为固定冻结 trainer 而绕过 `stage3_start` 包装,Stage2 result 缺少 `archive_binding.json`。运行结束后用未改动的 Stage2 source/checkpoint/SID/export manifest 经 `tools.stage2_runtime.archive_audit.create_binding` 生成绑定,并把其路径/SHA 与 Stage2 run_id、source_tree 补入 test_final 的 provenance 字段;Stage3 指标与训练记录未改动。

未调参、未换机制、未用性能重跑。
