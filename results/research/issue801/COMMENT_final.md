## Issue #801 完成记录：MME-SID Stage2 + Stage3

### 固定身份

- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq`
- 候选提交：`4adcb6f7bd1ed8bfd143d0aaf7674aff6714435c`（源码实现 `66b270ec5025dc7bc178368212bd72cceb333c9f`）
- 配置 SHA-256：`00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- 对齐证据：`results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/66b270ec5025dc7bc178368212bd72cceb333c9f__00ed04f4b50e__issue798.json`（ALIGNED）

### Stage2

- Run ID：`stage2_d15cd883bdde4422a3af9a2e88b2d5f9`
- 1000 epochs，single-card global batch 4096，seed 42，final-epoch checkpoint。
- 原始三码唯一数：`7,822 / 9,922`；碰撞率 `0.2116508768393469`（低于 0.40 闸门）。
- 扩展 SID：9,922 行全部唯一。
- `item_sids.json` SHA-256：`b66112878ebde22ff64c5ca7e30c184a9dd200e020dfb04df15eb8beba43ba4d`
- `sids_for_hgrec.npy` SHA-256：`70511a4677e279951a7470b173f93463eeb4b999050e030c6e15adb48da0a063`
- checkpoint SHA-256：`d4d4e69d4972a4fc57f8aa6b66a8983ebe850ddc1985842b7959ceffbafcc1ac`
- checkpoint 重载：`differing_items=0`
- 逐层占用：L1 25/256（max share 0.08285，entropy 4.3594）；L2 180/256（0.04183，6.7050）；L3 242/256（0.02106，7.3547）。
- 分层指标记录：`results/stage2_RQ-VAE/TIGER_2018_mmesid_rq/stage2_metrics/b66112878ebde22ff64c5ca7e30c184a9dd200e020dfb04df15eb8beba43ba4d.json`

### Stage3

- 当前 `stage3_T5Train/train_HG-Rec.py`（trainer SHA-256 `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`），in-test `decode_trace.npz`，**没有重放**。
- Generation：`Dec-07-2026_15-10-14`
- 协议：单卡 A100-40GB，world_size=1，150 epochs，seed 42，beam 20，infer 512；当前单卡分支 `BATCH_SIZE=1024`。
- `test_R@5 = 0.06612304214435653`
- `test_R@10 = 0.07815275310834814`（> 0.065，通过实验采纳线）
- `test_NDCG@5 = 0.05852472785700858`
- `test_NDCG@10 = 0.06237501706144372`
- `n_eval = 24772`
- Stage3 checkpoint SHA-256：`f1b52c29f2d1edce5ce2cf2293ede08add56190a6fcf579a7e33c17bc2e62450`
- in-test `decode_trace.npz` SHA-256：`8249bd74cb15394f36b2a183c89e11ba787cab528808655c112c1de417a4498c`，`rank_mismatches=0`。

### 协议偏差与归档状态

Issue 文本固定旧 trainer `a0780aa6…`、单卡 batch 4096；但仓库现行规则要求使用当前新版 Stage3 且禁止重放，当前 trainer 在单卡 40GB 上使用 batch 1024。实际运行按当前 trainer 完成，偏差如实记录。

Stage4 audit 结果：`PASS`，`archive_ready=true`；报告 `results/research/stage4/audits/audit_20261207T045213Z.json`。六件套已上传：

- R2：`r2:genrec/415/`
- `decode_trace.npz`：24,772 行，`rank_mismatches=0`
- 台账：`results/research/issue139/r2_ledger.json` 的 `415` 项

单卡 batch 为 1024；Stage4 契约现已接受单卡 40GB 的 1024 或 80GB 的 4096（均 accumulation 1），与当前 Stage3 trainer 的单卡分支一致。Issue 文本中的旧 trainer/4096 按历史 80GB 协议记录。

Stage3 产物保留在：

`results/stage3_T5Train/TIGER_2018_mmesid_rq/logs/Amazon_2018_Instruments/Dec-07-2026_15-10-14/`

Stage2 与 Stage3 实际结果均已记录，按 Issue 完成条件关闭。
