# Issue #667 — Rotation Trick 冻结协议实跑记录(2026-12-05)

对齐结论见 `results/research/issue354/mechanism_evidence/TIGER_2018_rot2_rq/alignment/83088739d872__1a236440215c__issue667.json`(ALIGNED)。本文件只记录 #667 要求的实验运行;指标不改变对齐判定。

## 版本

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq` |
| 机制修复提交 | `83088739d8725900484c2bccd146f2dc044ad711`(L3 真实残差承诺项;此前 #666 `f795cdcb9` 单次重建旋转) |
| 运行前 main | `5c6a1ac83f9f8d5bde3bffa01940a7084e4737d7` |
| 配置 | `VQ_TYPE=rot`,1000 epoch,seed 42,global batch 4096 |

## Stage2

| 项 | 值 |
|---|---|
| run_id | `stage2_f5db440d732a494ca82d08e2cf6d7d05` |
| 协议 | world_size 1(单卡分支),global batch 4096,1000 epoch,seed 42 |
| SID | `results/stage2_RQ-VAE/_runs/stage2_f5db440d732a494ca82d08e2cf6d7d05/TIGER_2018_rot2_rq/result/item_sids.json` |
| SID sha256 | `c3d33c89e1aa70296b9ac2ae7296525bf635c014c7c50537ffe581a4f55a64b9` |
| 三码碰撞 | `0.42612376536988505`(≥0.40,越闸;trainer 日志 raw 0.425922) |
| 分层指标 | `results/stage2_RQ-VAE/TIGER_2018_rot2_rq/stage2_metrics/c3d33c89….json` |
| L1 Hard ER | 4.0344 |
| L1 正/负前缀命中 | 0.15849 / 见指标文件 |
| L2 前缀数 / L3 三元组数 | 见指标文件(`distinct_l2_prefixes` / `distinct_l3_triples`) |
| 条件 log enrichment | 3.0366 bits |
| Stage2 状态 | completed,exit 0 |

Stage3 闸门:`collision 0.4261 ≥ 0.40`,按 #667 指示走既有越闸流程(`waive_collision=true`),记录为 out-of-gate measurement。

## Stage3 — 官方记录(ACCEPTANCE.json 冻结 trainer)

| 项 | 值 |
|---|---|
| generation | `results/stage3_T5Train/TIGER_2018_rot2_rq/logs/Amazon_2018_Instruments/Dec-05-2026_20-44-21` |
| trainer sha256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`(ACCEPTANCE.json `experiment_records.stage3.trainer_sha256`) |
| 协议 | 150 epoch,beam 20,seed 42,world_size 1,global train batch 4096,infer 512,`NO_EVAL=True`,`SKIP_TEST=False` |
| test_final | 同 generation 下 `test_final.json` |
| n_eval | 24,772 |
| test R@10 | **0.07859680284191829** |
| test R@5 | 0.06668819635071856 |
| test NDCG@10 | 0.06185379296685086 |
| checkpoint sha256 | `51b63366b29cb6631a41bb8782de7df03c38e6402751d4a77fb3d3730fc18339` |
| Stage4 audit | `FAIL`(`audit_20261205T101011Z`):test_final 无 `stage3_checkpoint_sha256`;audit 期望 batch 1024 而冻结 trainer 单卡为 4096;无 `decode_trace_manifest.json`;独立重放的 `decode_trace.npz` 无 `target_sid` 数组 |
| 结论 | R@10 低于 0.0845 线;按 `BELOW_BAR + collision gate waived` 记录 |

## Stage3 — HEAD trainer 漂移测量(非本轮官方记录)

| 项 | 值 |
|---|---|
| generation | `results/stage3_T5Train/TIGER_2018_rot2_rq/logs/Amazon_2018_Instruments/Dec-05-2026_20-16-56` |
| trainer sha256 | `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`(≠ ACCEPTANCE.json 冻结值) |
| 协议 | 150 epoch,beam 20,seed 42,world_size 1,global train batch 1024,infer 512 |
| test R@10 | 0.058856773776844826 |
| Stage4 audit | `PASS`,`archive_ready=true` |
| 标注 | `PROTOCOL_DRIFT`;不作为 #667 的冻结协议记录 |

## 说明

- 冻结 trainer `a0780aa6`(commit `9956a50d6`)运行期间,`stage3_T5Train/{train_HG-Rec,sid_beam_search,trace_identity}.py` 临时恢复为该 commit 版本;运行结束后已恢复 HEAD,工作树无残留改动。Stage3 单例与 MCP 启动路径未改。
- Stage4 audit 报告:`results/research/stage4/audits/audit_20261205T100605Z.json`。
- decode trace:冻结 trainer 早于逐样本 trace 写入;已用 `results/research/issue139/decode_trace.py` 以冻结 checkpoint 只读重放生成,`rank_mismatches=0`,`r10=0.0785968`,行数 24,772。
- R2:六件套已上传 `r2:genrec/356/`(upload_stage3.py,2026-12-05)。Stage4 对旧 trainer 的格式检查仍为 FAIL,原因见上表;归档与审计结论并列记录。
