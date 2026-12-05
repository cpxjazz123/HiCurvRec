# Issue #679 — LETTER 已对齐版完整 Stage2 + Stage3

授权身份(核对一致):树 `stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq`,源码提交 `0f15a6b132d8`,配置 SHA-256 `00ed04f4b50e…`,VQ_TYPE=vq、3×256、码字维度 32。单卡主机,global batch 4096 的冻结配方由单卡分支执行。

## Stage2

| 项 | 值 |
|---|---|
| run_id | `stage2_7aec1b0671b94031ae361625af25422d` |
| 协议 | 单卡、1000 epochs、seed 42;日志 `epochs=1000 batch_size_per_rank=4096` |
| 结果 | 1000/1000;final collision `0.093429`(raw_unique 8995/9922) |
| SID | `_runs/stage2_7aec…/TIGER_2018_letter5_rq/result/item_sids.json`,SHA-256 `001f90a9…935a22` |
| checkpoint | `rqvae_best.pth`,SHA-256 `7a322a07…4e10` |
| 分层指标 | L1 distinct 96、L2 prefix 3563、L3 trigram 8993、L3 collision `0.0936303`;L1 Hard ER 39.8869 |
| 指标记录 | `results/stage2_RQ-VAE/TIGER_2018_letter5_rq/stage2_metrics/001f90a9…935a22.json` |

Stage3 入场:sid_quality collision `0.0936303 < 0.40` 允许;诊断 quant_error `3.866`、effective_rank `17.80` 告警但非门槛。

## Stage3

| 项 | 值 |
|---|---|
| generation | `Dec-06-2026_01-15-27` |
| 协议 | 150/150 epochs,seed 42,beam 20,world_size 1;单卡分支 per-process/global train batch 1024,infer 512(4 卡冻结配方为每进程 1024×4=4096) |
| test_final | R@5 `0.0588164`,R@10 `0.0697562`,NDCG@5 `0.0502655`,NDCG@10 `0.0537597`,n_eval 24772 |
| checkpoint | `HG_Rec_best.pth`,SHA-256 `20fa0336…4767` |
| trainer SHA-256 | `83618216…4cf` |
| 判读 | R@10 `0.069756 > 0.065` 采纳线;低于冻结基线 `0.1036` |

decode trace 已由该 generation 生成(`decode_trace.npz`、`decode_trace_table.csv`、manifest、shards),upload_stage3 的六件套校验通过后归档 **r2:genrec/362/**:`TIGER_2018_letter5_rq/`(Stage2 源码与 archive_binding/export_manifest)、`item_sids.json`、`rqvae_best.pth`、`recall.json`、`decode_trace.npz`、`decode_trace_table.csv`;台账 `results/research/issue139/r2_ledger.json` 的 `362`。

## 记录

- 本 issue 只授权该固定版本与配置,未调参、未换机制、未重跑。
- Stage2/Stage3 产物路径、SID/checkpoint SHA 与指标文件如上。
