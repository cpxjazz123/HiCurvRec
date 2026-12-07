# Issue #899 — HypRQ-VAE v2 对齐版单次完整 Stage2/Stage3 实跑

## 结论

按 Issue #899 锁定的版本完成单次 Stage2(1000 epoch)与 Stage3(150 epoch),
Stage4 审计 **PASS**,R2 归档 **r2:genrec/439/**。

- 固定候选:commit `18c85ea1cb5ce26aa4846364086058e05fe18698`,
  tree commit `38e66a6cde4bad34d46376822cf2da73f08f9e73`,
  config SHA256 `1fe4e379f07aa843d15be75e16cac39df775e36d3bcd4947360f65dcfef70a1d`
- v2 对齐证据:`results/research/issue354/mechanism_evidence/TIGER_2018_hyprq_rq/alignment/38e66a6cde4b__1fe4e379f07a__issue896.json`
  (`ALIGNED`)

未调参、未使用多种子、未重跑。

## Stage 2

- run_id: `stage2_820b5311141f43b0a370521b519c1781`
- 模式: single-GPU,per-rank/global batch **4096**,seed 42,1000 epoch
- 更新:每 mini-batch 一次 `optimizer.step()` + `scheduler.step()`;
  `steps_per_epoch=3`,`total_steps=3000`,`warmup_steps=150`
- 参数:Adam,lr 1e-3,weight decay 0.0,grad clip 1.0,beta 0.25,quant_loss_weight 1.0
- smoke: PASS(1 epoch;levels 256/253/256,collision 0.030236)
- 终点:

| 指标 | 值 |
|---|---|
| final collision(三码) | **0.09534368070953436** |
| 三码唯一 / 商品 | 8,975 / 9,922 |
| 扩展后唯一 SID | 9,922 / 9,922 |
| final reconstruction | 8.253996929852292e-05 |
| final quantisation | 0.00020521602709777653 |
| final total loss | 0.00028775600367225707 |
| wall time | 140.0 s |

- 产物:
  - `item_sids.json` sha256 `4728fdfabbee1422303e114b8c4cb80e003b03294049397ac1080976b06a0f71`
  - `rqvae_best.pth` sha256 `0f21f52c2b53ea254f5bf12a806804992d72fd605f886be1881c8a3b8502d512`
  - `export_manifest.json`:`differing_items=0`(canonical SID 从 checkpoint 重写;原导出差异 24)
  - checkpoint 重载:canonical `item_sids.json` 前 3 码差异 **0/9,922**
    (`results/research/issue899/reload_check.json`)
  - 旧 `sids_for_hgrec.npy` 是重写前快照(24 件与 canonical 不同),Stage3/R2 均使用
    canonical `item_sids.json`,未使用该 npy。

### Stage2 分层指标(CLAUDE §63)

记录:`results/stage2_RQ-VAE/TIGER_2018_hyprq_rq/stage2_metrics/4728fdfabbee1422303e114b8c4cb80e003b03294049397ac1080976b06a0f71.json`

| 指标 | 值 |
|---|---|
| L1 Hard ER | 122.314848 |
| L1 distinct | 234 |
| distinct L2 prefixes | 5,440 |
| distinct trigrams | 8,975 |
| L3 Collision | 0.09544447 |
| L3 Refinement Gain | 1.343272 bits |
| Conditional G3 | 1.097653 bits |
| L1 pos / neg prefix hit | 0.082883 / 0.008382 |

## Stage 3

- generation:`results/stage3_T5Train/TIGER_2018_hyprq_rq/logs/Amazon_2018_Instruments/Dec-08-2026_09-03-46`
- 模式:single-GPU,world_size 1;train batch **1024**/process(global 1024),
  infer 512;150 epoch,beam 20,seed 42,`NO_EVAL=True`,`SKIP_TEST=False`
- 结果:

| 指标 | 值 |
|---|---|
| test_R@5 | **0.05502179880510254** |
| test_R@10 | **0.06580009688357823** |
| test_NDCG@5 | **0.047484299339006636** |
| test_NDCG@10 | **0.05095779994084959** |
| n_eval | 24,772 |
| completed epochs | 150 |
| stage3 checkpoint SHA256 | `2997bc1c9ebee21d10849ed00471ac1254662a43dfa101a977fc451d897eed47` |
| stage3 trainer SHA256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf` |

**batch 口径偏差**:Issue 提到的参考原协议 `a0780aa6…` 使用 batch 4096;
现行 `stage3_T5Train/train_HG-Rec.py` 在单卡分支按 `BATCH_SIZE=1024` 运行
(global 1024,infer 512)。这是冻结协议的现行单卡口径,按要求如实记录,
未改动 trainer 或 batch。

## Stage 4

- audit:`results/research/stage4/audits/audit_20261207T222928Z.json`
- `verdict=PASS`,`archive_ready=true`,`mode=single-gpu`,`issues=[]`
- in-test `decode_trace.npz`、shards、manifest、`decode_trace_table.csv`
  均已由 final test 同轮生成。

## R2

- 编号:**439**;路径 `r2:genrec/439/`
- 54 个文件,包含六件套:
  `TIGER_2018_hyprq_rq/` 源码、`item_sids.json`、`rqvae_best.pth`、
  `recall.json`、`decode_trace.npz`、`decode_trace_table.csv`
- ledger:`results/research/issue139/r2_ledger.json` 编号 439,
  逐文件 SHA-256 已记录。
- 上传命令:
  `genrec_env/bin/python3.10 results/research/issue139/upload_stage3.py TIGER_2018_hyprq_rq --generation Amazon_2018_Instruments/Dec-08-2026_09-03-46`

## 产物

- `results/research/issue899/REPORT.md`(本文)
- `results/research/issue899/stage2_metrics.py` / `stage2_metrics.json`
- `results/research/issue899/reload_check.py` / `reload_check.json`
- `results/research/issue354/REPORT_354.md` 已更新本组 Stage3/R2 行
