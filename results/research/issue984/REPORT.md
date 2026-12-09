# Issue #984 LAMIA facet 独立性最小修复报告

日期:2026-12-09。ARM `stage2_RQ-VAE/reproduce/TIGER_2018_lamia_rq`;修复提交 `3feac6349859`;config `c9f84367996d…`。未启动正式 Stage2/Stage3。

## 1. 诊断与修复

- 诊断:三个 Sentence-T5 视图的连续 palette 已去相关,但三套 KMeans 分区仍共享商品身份信号,collision 0.547。
- 修复(同 ARM):
  - facet 视图改为 **2 个 384-d 语义块**(来自固定正交旋转 `Q=QR(Gaussian,seed=42)`,输入 `(eQ)` 的两半)+ **1 个 32-d 冻结 LETTER SASRec 协同 facet**;
  - 保留 L=3、K=256、逐 facet 独立 KMeans、重建项、cosine 去相关 0.1;
  - 新增 **码级 HSIC/MI 型惩罚**:对三套 KMeans 软分配(温度 0.1)的中心化交叉协方差 `A_l^T A_m/n` 的平方和取均值,权重 `lambda_code=0.1`;centroids 用 KMeans 结果 detached 作为目标。
- 所有随机点通过 `tools/research/determinism/run_det.py`,seed 42、严格 deterministic、KMeans 工厂固定 seed/n_init=1/lloyd + 单线程。

## 2. 确定性(Phase A,2×10 epoch)

| run | first_batch | init | epoch-loss | SID |
|---|---|---|---|---|
| r1 | `a98f6fed…` | `dca05e6c…` | `dfbfab6c…` | `9a7747c1…` |
| r2 | 同 | 同 | 同 | 同 |

**四个字段逐位一致,Phase A PASS。**

## 3. 80-epoch sentinel(`run_det`,seed 42)

`results/research/issue984/sentinel/`:

| facet | active | perplexity | K_eff | sigma2 |
|---|---|---|---|---|
| 0(语义 384) | 256 | 149.93 | 106.26 | 6.73e-5 |
| 1(语义 384) | 256 | 155.38 | 119.33 | 5.73e-5 |
| 2(协同 32) | 256 | 230.46 | 70.76 | 1.13e-2 |

- 三码 **collision = 0.148760**(修复前 0.547168,目标 ≤0.40);占用 `[256,256,256]`;checkpoint/质心重载 **0/9,922**;`K_eff` 最小 70.76 > 1.1。
- `determinism` 块来自 `sentinel/run.json`;`epoch_loss_sha 52a11741…`,`sid_sha e5bad50f…`。
- 1-epoch scale audit(`scale/`):recon 0.009865、contrastive 0.008413、code 2.22e-9;post collision 0.124068、reload 0。

## 4. v2 证据与审计

- 新证据:`results/research/issue354/mechanism_evidence/TIGER_2018_lamia_rq/alignment/3feac6349859__c9f84367996d__arXiv_2409.07276v3.json`(`genrec.alignment/2`,`ALIGNED`,4 behaviours,`determinism` 块)。
- `parameter_alignment` 保留四键,记录 `palette_heads=3`(2 语义 + 1 协同)、`kmeans_K=256`、`contrastive_weight=0.1`、`lambda_code=0.1`、`recon_target`。
- `audit_ten.py --all`:**LAMIA ALIGNED,全仓 29/29 ALIGNED**;collision 0.148760 不再触发 >0.40 warning。

## 5. 边界

未改 Stage3/评估协议,未重跑正式 Stage2/Stage3;未调参扫网格。
