# Issue #994 SimCIT 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_simcit_rq`;锁定提交 `70119a987b88`;config `01ad9c5081aa…`。只跑 Stage2 + Stage3,未做 Stage4/R2。

## Stage2(Stage2 MCP,1000 epoch,单卡)

- 启动:`mcp__stage2_start reproduce/TIGER_2018_simcit_rq`;run_id `stage2_111d8b1cf95648558f5b3211ac3bd970`。
- 1000 epoch 完成;trainer collision **0.161661**,raw unique 8,318/9,922。
- 导出 `item_sids.json` SHA-256 **`32052582058d65f36eb053cddc2aa02ecd432342876e9d34283d8c51f4f62443`**;export manifest `tokens_match=true`。
- 最终 SID 三码 collision **0.161258**(8,322/9,922);占用 `[152,201,203]`;四码唯一 9,922。
- Stage3 checkpoint SHA-256 `f26fc67be295…`。

## Stage3(冻结协议)

- 生成 `results/stage3_T5Train/TIGER_2018_simcit_rq/logs/Amazon_2018_Instruments/Dec-10-2026_03-09-37`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;SID SHA `32052582…`。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.077789** | 0.072138 | **+0.005651** | **+0.007389** |
| test_R@5 | 0.065275 | — | — | — |
| test_NDCG@5 | 0.057551 | — | — | — |
| test_NDCG@10 | 0.061561 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.007389),也高于 legacy `0.072138`(+0.005651)。

## 边界

未做 Stage4、未做 R2、未写额外审计/归档产物;未改机制/配置/seed;单次运行,旧值保留为 legacy。
