# Issue #668 — QINCo 冻结协议实跑记录(2026-12-05)

对齐结论见 `results/research/issue354/mechanism_evidence/TIGER_2018_qinco3_rq/alignment/a230045e752a__41abb9add194__issue668.json`(ALIGNED)。本文件只记录 #668 要求的实验运行;指标不改变对齐判定。

## 版本

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq` |
| 机制修复提交 | `a230045e752afc55dcecb6d16deaa80af3668319`(基础码字先进入残差块) |
| 回归基线 | #662 `1e4e91c63510166fd6fc5f97bd3cc2eea7309af4` |
| 配置 | `VQ_TYPE=qinco`,1000 epoch,seed 42,global batch 4096 |

## Stage2

| 项 | 值 |
|---|---|
| run_id | `stage2_3b241c6710744926998313a428cead99` |
| 协议 | world_size 1(单卡分支),global batch 4096,1000 epoch,seed 42 |
| SID | `results/stage2_RQ-VAE/_runs/stage2_3b241c6710744926998313a428cead99/TIGER_2018_qinco3_rq/result/item_sids.json` |
| SID sha256 | `14c4c127a2769a0bd5795e97b59c7e41b68f9c51d5593f96db94cc16dab7594c` |
| 三码碰撞 | `0.9984882080225761`(≥0.40,越闸 waived;仅 15 个不同三码) |
| quant_error / effective rank | 7.468 / 1.079(严重塌缩告警) |
| 分层指标 | `results/stage2_RQ-VAE/TIGER_2018_qinco3_rq/stage2_metrics/14c4c127….json` |
| L1 Hard ER / L1 正命中 | 1.0627 / 0.5427 |
| 条件 log enrichment | 0.1537 bits |
| Stage2 状态 | completed,exit 0 |

Stage3 闸门:`collision 0.9985 ≥ 0.40`,按 #668 指示走既有越闸流程(`waive_collision=true`),记录为 out-of-gate measurement。

## Stage3 — 官方记录(ACCEPTANCE.json 冻结 trainer)

| 项 | 值 |
|---|---|
| generation | `results/stage3_T5Train/TIGER_2018_qinco3_rq/logs/Amazon_2018_Instruments/Dec-05-2026_21-35-59` |
| trainer sha256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`(ACCEPTANCE.json 冻结值) |
| 协议 | 150 epoch,beam 20,seed 42,world_size 1,global train batch 4096,infer 512,`NO_EVAL=True`,`SKIP_TEST=False` |
| n_eval | 24,772 |
| test R@10 | **0.08356208622638463** |
| test R@5 | 0.07246084288713063 |
| test NDCG@10 | 0.0685127367717927 |
| checkpoint sha256 | `302cb226dc1ead2a8771e819aad11fca6320f42361ba7ce88fde34ca7851738e` |
| decode trace | 24,772 行,`rank_mismatches=0`,R@10 一致;`sid_in_final_rate=0.09866`,`final20` 阶段占 90.10% |
| R2 | 六件套已上传 `r2:genrec/358/` |
| Stage4 audit | `FAIL`(`audit_20261205T110247Z`):旧 trainer 的 test_final 无 `stage3_checkpoint_sha256`;audit 期望 batch 1024 而冻结单卡为 4096;无 `decode_trace_manifest.json`;独立重放 trace 无 `target_sid` 数组 |
| 结论 | R@10 低于 0.0845 线;按 `BELOW_BAR + collision gate waived` 记录;SID 严重塌缩(90% 样本 SID 不在最终 beam) |

## 说明

- 冻结 trainer `a0780aa6`(commit `9956a50d6`)运行期间,`stage3_T5Train/{train_HG-Rec,sid_beam_search,trace_identity}.py` 临时恢复为该 commit 版本;运行结束后已恢复 HEAD,工作树无残留改动。
- Stage4 audit 报告:`results/research/stage4/audits/audit_20261205T110247Z.json`。
- 本次实跑不改变 QINCo 对齐结论(ALIGNED);所有指标为实验记录。
