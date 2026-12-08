# Issue #915 — RQ-OPQ v2 对齐版单次完整 Stage2 / Stage3 实跑

## 结论

固定版本 `TIGER_2018_rqopq_rq` 的 v2 对齐版已完成一次完整的 1000-epoch Stage2
与 150-epoch Stage3，无调参、无多种子、无重跑。Stage4 审计 **PASS**，
六件套已归档到 R2 `r2:genrec/445/`。

| 指标 | 值 |
|---|---|
| Stage2 run | `stage2_7a9439ef79e74030a9cf41a2f08c0bb2` |
| Stage2 预算 | 1000 epoch，单卡 global batch 4096，seed 42 |
| 导出 SID SHA-256 | `88955641d276479f690218ec8b20fff69bacceda7975445efd2dd575d46cb1d4` |
| Stage2 L3 collision | **0.090204** |
| Stage3 test_R@10 | **0.063580** |
| Stage3 test_R@5 | 0.053246 |
| Stage3 test_NDCG@5 | 0.045853 |
| Stage3 test_NDCG@10 | 0.049190 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/445/`**，53 files |

`test_R@10 = 0.063580`，低于当前 0.065 采纳门槛。按 Issue 要求只记录，不调参、
不换 seed、不重跑。

## 固定版本

- ARM：`TIGER_2018_rqopq_rq`（`stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq/`）
- 候选提交：`514fc0d7ee37f5c4384c33fdbca2bf9e485c6d0b`（子树
  `7a0d9089718026533caa0dc57c2f94873e20c7d8`）
- 配置 SHA256：`b401e967386cdd1768c927137e0018fe2870121d8f87454c2327b49533b3de5a`
- v2 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/alignment/7a0d90897180__b401e967386c__issue914.json`
  （`ALIGNED`，`approximate_adaptation`）

## Stage2

| 项 | 值 |
|---|---|
| run_id | `stage2_7a9439ef79e74030a9cf41a2f08c0bb2` |
| 实际训练 world_size | 1（single-gpu） |
| batch_size_per_rank / global | 4096 / 4096 |
| steps_per_epoch | 3 |
| total_steps / warmup_steps | 3000 / 150 |
| 完成 epoch | 1000 |
| wall time | 101.9 s |
| 训练末 collision（模型 raw） | 0.090304 |
| 导出 SID L3 collision | 0.090204 |
| 正交误差 `max\|RᵀR−I\|` | **3.77e-7** |
| stage2_metrics | `results/stage2_RQ-VAE/TIGER_2018_rqopq_rq/stage2_metrics/88955641d276479f690218ec8b20fff69bacceda7975445efd2dd575d46cb1d4.json` |

分层指标（读取 Stage3 结果前生成）：`l1_hard_er=11.528723`，
`l1_positive_hit_rate=0.089012`，`l1_negative_hit_probability=0.007721`，
`conditional_log_enrichment_bits=1.772650`，`codebook_occupancy=245/245/236`，
`distinct_l2_prefixes=6368`，`distinct_trigrams=9027`，
`l3_refinement_gain_bits=0.740991`。

### checkpoint 重载与导出核对

- canonical `item_sids.json` 重载：**0 / 9,922 差异**。
- trainer 原始导出（`item_sids.trainer.json` / `sids_for_hgrec.npy`）与 canonical
  相差 **42 / 9,922** 行；`export_manifest.json` 记录
  `original_differing_items=42`、`rewritten_from_checkpoint=true`、
  最终 `differing_items=0`。Stage3 消费的是 rewritten `item_sids.json`，
  此偏差如实记录。

## Stage3

| 项 | 值 |
|---|---|
| variant | `TIGER_2018_rqopq_rq` |
| generation | `results/stage3_T5Train/TIGER_2018_rqopq_rq/logs/Amazon_2018_Instruments/Dec-08-2026_14-37-01` |
| world_size | 1（single-gpu） |
| batch_size / infer_size | **1024 / 512**（每进程；global 1024） |
| stage3_trainer_sha256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |
| stage3_checkpoint_sha256 | `b96a856371598f7e955759ba795dcfdf2e939745a93b948fa81c9a2a7bfd46fc` |
| n_eval | 24,772 |
| 训练 wall time | 约 20.1 min（150 epoch） |

**协议偏差（如实记录）**：Issue 引用的 `a0780aa6…` / `batch_size=4096` 是四卡
口径；本次只有 1 张可见 GPU，冻结 trainer 的单卡分支使用 `BATCH_SIZE=1024`、
infer 512、global batch 1024。未为凑 4096 改成四卡，也未重跑。

最终 `test_final.json` 同轮写出 `decode_trace_shards/rank0.npz`、
`decode_trace_manifest.json`、合并 `decode_trace.npz`、
`decode_trace_table.csv`、`HG_Rec.log` 与 `training_metrics.jsonl`。
manifest 记录 `world_size=1`、`batch_size_per_rank=1024`、
`global_batch_size=1024`、`epochs=150`、`beam_size=20`。

## Stage4

`mcp__genrec_stage4_audit --arm TIGER_2018_rqopq_rq --generation <generation>`:

```
counts: PASS 1 / INCOMPLETE 0 / FAIL 0
archive_ready: 1
```

审计报告：`results/research/stage4/audits/audit_20261208T040106Z.json`。

## R2 归档

`results/research/issue139/upload_stage3.py TIGER_2018_rqopq_rq --generation <generation>`
上传到 **`r2:genrec/445/`**，53 个文件，包含六件套：

- `TIGER_2018_rqopq_rq/`（Stage2 源码 + config + `archive_binding.json`）
- `item_sids.json`
- `rqvae_best.pth`
- `recall.json`（24 keys）
- `decode_trace.npz`
- `decode_trace_table.csv`

编号、逐文件 SHA-256、note 记录在
`results/research/issue139/r2_ledger.json` 的键 `445`。

## 约束

未调参、未使用多种子、未重跑；Stage2/Stage3 均只运行一次。全部证据在
`results/research/issue915/`、`results/stage2_RQ-VAE/_runs/stage2_7a9439ef79e74030a9cf41a2f08c0bb2/`、
`results/stage3_T5Train/TIGER_2018_rqopq_rq/` 与 R2 `445`。
