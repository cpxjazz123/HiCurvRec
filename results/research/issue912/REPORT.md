# Issue #912 — DIGER v2 对齐版单次完整 Stage2 / Stage3 实跑

## 结论

固定版本 `TIGER_2018_diger_rq` 的 v2 对齐版已完成一次完整的 1000-epoch Stage2
与 150-epoch Stage3,无调参、无多种子、无重跑。Stage4 审计 **PASS**,
六件套已归档到 R2 `r2:genrec/444/`。

| 指标 | 值 |
|---|---|
| Stage2 run | `stage2_837bae075ca34f7fb51341607ec874b9` |
| Stage2 预算 | 1000 epoch,单卡全局 batch 4096,seed 42 |
| 导出 SID SHA-256 | `16b5b1711d3d0e1f24ab3bcb4005f0d15ba059a3fc9425e2b7120847d00025d5` |
| Stage2 L3 collision | **0.199758** |
| Stage3 test_R@10 | **0.078839** |
| Stage3 test_R@5 | 0.068101 |
| Stage3 test_NDCG@5 | 0.060130 |
| Stage3 test_NDCG@10 | 0.063602 |
| Stage4 | **PASS**,archive_ready |
| R2 | `r2:genrec/444/`(55 files) |

`test_R@10 = 0.078839 > 0.065`(当前采纳门槛),但该分数只作实验记录,不改变
v1/v2 的机制对齐判定。

## 固定版本

- ARM:`TIGER_2018_diger_rq`(`stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq/`)
- 候选提交:`8ee91f7dbb51fe19f9f407b7e670ecf96f15bcea`(子树 `3867097baee9`)
- 配置 SHA256:`181554ca3e6fbc9dce355fcb4568cb5541c0196f869a644af626b97825b15ea5`
- v2 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_diger_rq/alignment/3867097baee9__181554ca3e6f__issue911.json`
  (`ALIGNED`,`approximate_adaptation`)

## Stage2

真实入口经 `stage2_start` 派发,冻结 1000 epoch;worker 日志:

| 项 | 值 |
|---|---|
| run_id | `stage2_837bae075ca34f7fb51341607ec874b9` |
| world_size | 1(single-gpu) |
| batch_size_per_rank / global | 4096 / 4096 |
| steps_per_epoch | 3 |
| total_steps / warmup_steps | 3000 / 150 |
| 完成 epoch | 1000 |
| wall time | 87.4 s |
| 训练末 collision(模型 raw) | 0.233421 |
| 导出 SID L3 collision | 0.199758 |
| stage2_metrics | `results/stage2_RQ-VAE/TIGER_2018_diger_rq/stage2_metrics/16b5b1711d3d0e1f24ab3bcb4005f0d15ba059a3fc9425e2b7120847d00025d5.json` |

分层指标(在读取 Stage3 结果前生成):`l1_hard_er=1.549738`,
`l1_positive_hit_rate=0.055506`,`l1_negative_hit_probability=0.035817`,
`conditional_log_enrichment_bits=3.456583`,`distinct_full`/occupancy
`179/143/154`,`l3_refinement_gain_bits=2.107078`。

### checkpoint 重载与导出核对

从 `rqvae_best.pth` 重新加载并重算 SID:

- 与最终 `item_sids.json` 比较:**0 / 9,922 差异** —— 满足 0 差异要求。
- 与 `item_sids.trainer.json` / `sids_for_hgrec.npy` 比较:2,869 / 9,922 差异。
  `export_manifest.json` 记录 `original_differing_items=2869`、
  `rewritten_from_checkpoint=true`、`differing_items=0`;框架的导出策略已用
  checkpoint 重写 canonical `item_sids.json`(Stage3 消费的正是该文件)。
  `item_sids.trainer.json` 与 `sids_for_hgrec.npy` 保留 trainer 原始导出,
  不是 Stage3 输入。此偏差如实记录。

## Stage3

`stage3_start` 冻结协议:150 epoch、beam 20、seed 42、`SKIP_TEST=False`、
`RECORD_DECODE_TRACE=True`。

| 项 | 值 |
|---|---|
| variant | `TIGER_2018_diger_rq` |
| generation | `results/stage3_T5Train/TIGER_2018_diger_rq/logs/Amazon_2018_Instruments/Dec-08-2026_13-46-38` |
| world_size | 1(single-gpu) |
| batch_size / infer_size | **1024 / 512**(每进程;global 1024) |
| stage3_trainer_sha256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |
| stage3_checkpoint_sha256 | `2a657d2960e08a94a3d9f5b0aef9fa82dba0ec58ebe2249fb7b02cb38b2e3bae` |
| n_eval | 24,772 |
| 训练 wall time | 约 19.6 min(150 epoch) |

**协议偏差(如实记录)**:Issue 引用的参考协议 `a0780aa6…` / `batch_size=4096`
是四卡口径;本次可见 GPU 只有 1 张,冻结 trainer 的单卡分支在 40GB 卡上
使用 `BATCH_SIZE=1024`、infer 512,global batch 1024(四条归档契约仍满足:
`BATCH_SIZE=1024` per rank、in-trace、`stage3_checkpoint_sha256`、rank0
barrier)。未为对齐 4096 而改成四卡,也未重跑。

最终 `test_final.json` 同时写入 in-test decode trace:
`decode_trace_shards/rank0.npz`、`decode_trace_manifest.json`、
`decode_trace.npz`、`decode_trace_table.csv`、`HG_Rec.log`、
`training_metrics.jsonl`。manifest 记录 `world_size=1`、
`batch_size_per_rank=1024`、`global_batch_size=1024`、`epochs=150`、
`beam_size=20`。

## Stage4

`mcp__genrec_stage4_audit --arm TIGER_2018_diger_rq --generation <generation>`:

```
counts: PASS 1 / INCOMPLETE 0 / FAIL 0
archive_ready: 1
```

审计报告:`results/research/stage4/audits/audit_20261208T030900Z.json`。
SID/checkpoint/export/archive 绑定、per-user predictions、in-test trace shards 与
manifest、merged trace identity/recall/rank 复现、metrics stream 与冻结协议均通过。

## R2 归档

`results/research/issue139/upload_stage3.py TIGER_2018_diger_rq --generation <generation>`
上传到 **`r2:genrec/444/`**,55 个文件,包含六件套:

- `TIGER_2018_diger_rq/`(Stage2 源码 + config + `archive_binding.json`)
- `item_sids.json`
- `rqvae_best.pth`
- `recall.json`(24 keys)
- `decode_trace.npz`
- `decode_trace_table.csv`

编号、逐文件 SHA-256、note 记录在
`results/research/issue139/r2_ledger.json` 的键 `444`。
同臂历史归档 `403` 保留。

## 约束

未调参、未使用多种子、未重跑;Stage2/Stage3 均只运行一次。全部证据在
`results/research/issue912/`、`results/stage2_RQ-VAE/_runs/stage2_837bae075ca34f7fb51341607ec874b9/`、
`results/stage3_T5Train/TIGER_2018_diger_rq/` 与 R2 `444`。
