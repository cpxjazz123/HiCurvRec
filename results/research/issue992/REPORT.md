# Issue #992 PAT 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_pat_rq`;锁定提交 `88fea060b56f466a3ca7208bbab2ea3ed7bb0234`;config `8fb1f135e1ef…`。只跑 Stage2 + Stage3,未做 Stage4/R2。

## Stage2(Stage2 MCP,1000 epoch,单卡)

- 启动:`mcp__stage2_start reproduce/TIGER_2018_pat_rq`;run_id `stage2_da8bac0f0abc4e9b8a9a9539f1493fae`。
- 1000 epoch 完成,wall 140.4 s;`epoch=1000` loss 0.000265423;trainer collision **0.086475**,raw unique 9,064/9,922。
- 导出 `item_sids.json` SHA-256 **`de5a33fac8f250080f9d16432d6c028422f295077b1dba264720ea3d9e59ef12`**;export manifest `tokens_match=true`,differing 0。
- 三码 collision **0.086676**(9,062/9,922);占用 `[256,256,256]`;四码唯一 9,922。
- checkpoint:`.../result/rqvae_best.pth`;Stage3 checkpoint SHA-256 `7c4f4a53…`。

## Stage3(冻结协议)

- 生成 `results/stage3_T5Train/TIGER_2018_pat_rq/logs/Amazon_2018_Instruments/Dec-10-2026_01-58-57`。
- 单卡、per-rank batch 1024、infer 512、150 epoch、seed 42、beam 20;`stage3_world_size=1`,`stage3_completed_epochs=150`。
- `n_eval=24,772`;SID SHA `de5a33fa…`。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.070967** | 0.074641 | -0.003674 | **+0.000567** |
| test_R@5 | 0.058978 | — | — | — |
| test_NDCG@5 | 0.050695 | — | — | — |
| test_NDCG@10 | 0.054539 | — | — | — |

判定:高于确定性单卡基线 `0.0704`(+0.000567),低于 legacy `0.074641`(-0.003674)。

## 边界

- 未做 Stage4、未做 R2、未写额外审计/归档产物。
- 未改机制/配置/seed;单次运行,旧值保留为 legacy。
- 运行时曾遇到 Stage2 MCP 的 persisted workspace 冲突(并发 #988 gate),未绕过;重试后由 MCP 正常完成。
