# Issue #993 CARD / NU-RQ-VAE 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_card_rq`;锁定提交 `8648499147a4918a18ba4001f9c747a7ff1ca395`;config `6551f6f2a016…`。只跑 Stage2 + Stage3,未做 Stage4/R2。

## Stage2(Stage2 MCP,1000 epoch,单卡)

- 启动:`mcp__stage2_start reproduce/TIGER_2018_card_rq`;run_id `stage2_cb7b3b3b755a452cab3b1ccb17e9e117`。
- 1000 epoch 完成;trainer collision **0.098468**,raw unique 8,945/9,922。
- 导出 `item_sids.json` SHA-256 **`654083a74f2f4f7db7e5d6a6d6d848cc012eb4d52ecfa5d2a2a9954d86d8d4c1`**;export manifest `tokens_match=true`。
- 最终 SID 三码 collision **0.052409**(9,402/9,922);逐层占用 `[249,256,256]`;四码唯一 9,922。
- Stage3 checkpoint SHA-256 `146edd5178b0…`。

## Stage3(冻结协议)

- 生成 `results/stage3_T5Train/TIGER_2018_card_rq/logs/Amazon_2018_Instruments/Dec-10-2026_02-34-48`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;SID SHA `654083a7…`。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.073551** | 0.075488 | -0.001937 | **+0.003151** |
| test_R@5 | 0.062772 | — | — | — |
| test_NDCG@5 | 0.054415 | — | — | — |
| test_NDCG@10 | 0.057882 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.003151),低于 legacy `0.075488`(-0.001937)。

## 边界

未做 Stage4、未做 R2、未写额外审计/归档产物;未改机制/配置/seed;单次运行,旧值保留为 legacy。
