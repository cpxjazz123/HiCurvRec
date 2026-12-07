# Issue #866 — DRQ (base DRQ-VAE) v2 对齐版完整 Stage2/Stage3(单次冻结协议)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq` |
| 候选提交 | `9d372b450b7fc854327b63b0c46a88afcb332df2` |
| source digest | `04980ed0bc7952c63b7735aa90004b9713bdca35a42ca5753a9d6dfbcad825df` |
| 配置 SHA-256 | 无 `config/train_config.json`(源码常量) |
| 对齐证据 | `.../TIGER_2018_drqk_rq/alignment/38a04b05b4a6__noconfig__issue862.json`(ALIGNED,9/9) |
| Stage2 run | `stage2_6e76ef9265a94c0c92a41f36f2c98000` |
| SID SHA-256 | `cc050d834da47062443fcb5dd064454d1aa189318903a8c1301f84d7ffb19e72` |
| checkpoint SHA-256 | `aa2ca559bad38daa56f596cd6212b9bbd0868ab90a242b08eea2552c81e448ac` |
| Stage3 generation | `Dec-08-2026_05-31-21` |

## Stage2(1000 epoch,单卡分支)

Stage 1 纯连续重建(`λ=0`,RQ 栈不入图),per-batch 更新 3 步/epoch,scheduler horizon 3000 步;终点执行 residual K-Means refit。

| 项 | 实测 |
|---|---|
| 总墙钟 | **82.45 s** |
| pre-refit collision | **0.984479**(Stage1 最近码分配高度集中) |
| **post-refit collision** | **0.100786** |
| active codes | **256 / 256 / 256** |
| perplexity | 169.001 / 135.710 / 147.756 |
| `O_π` | 0.045069 / 0.351855 / 0.539788 |
| `K_eff` | **22.188 / 2.842 / 1.853** |
| `σ²` | 0.00463209(`1.0×Var(Z)`) |
| 重载一致性 | `differing_items=0`(canonical JSON;trainer npy 差 8 项,已被 export-check 修正) |
| L1 Hard ER | **9.87480** |
| L1 正/负前缀命中(诊断) | 0.07739 / 0.00784 |
| 不同 L2 前缀 / 三码 | 5,793 / 8,922 |
| L3 Refinement Gain | **0.93921 bit** |
| 熵 | 7.40089 / 12.08482 / 13.02403 bit |

100-epoch 哨兵为 post-refit collision 0.081435、active 256/256/256、`K_eff` 30.47/3.19/1.90;正式 1000 epoch 后 post-refit collision **0.100786**,仍远低于 0.40 门槛。质量闸门放行(quant_error 0.114 仅诊断 warning)。

## Stage3(单卡,150 epoch,seed 42,beam 20)

- 生成目录:`results/stage3_T5Train/TIGER_2018_drqk_rq/logs/Amazon_2018_Instruments/Dec-08-2026_05-31-21/`
- 单卡 batch **1024**(global 1024;冻结 4 卡口径 16384),infer 512;trainer SHA-256 **`83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`**。
- 训练 1,378.5 s 完成 150 epoch;test 24,772 用户。

| 指标 | v2 本次 | 旧版 #714 |
|---|---|---|
| `test_R@5` | **0.066083** | — |
| `test_R@10` | **0.081180** | 0.081705 |
| `test_NDCG@5` | **0.056808** | — |
| `test_NDCG@10` | **0.061642** | — |

本次 R@10 与旧版几乎持平(-0.000525,相对 -0.64%),仍显著高于 0.065 门槛。

- in-test decode trace:24,772 行、`rank_mismatches=**0**`、`sid_in_final=0.096238`、`L1_rank_median=30`;
  分阶段占比 step1 0.5941 / step2 0.2819 / step3 0.0201 / final20 0.0077。
- Stage4 audit:**PASS**(`results/research/stage4/audits/audit_20261207T185648Z.json`),`archive_ready=1`。
- R2:**`r2:genrec/437/`**,48 文件;六件套齐全(`stage2` 源码树、`item_sids.json`、`rqvae_best.pth`、`recall.json` 24 键、`decode_trace.npz`、`decode_trace_table.csv`)。

## 结论

- 机制对齐不变:`ALIGNED`(paper path,9/9;全仓 21/21)。
- Stage2:连续 Stage 1 的最近码分配在 1000 epoch 后高度集中(pre-refit collision **0.9845**),但终点 residual K-Means refit 把 post-refit collision 降到 **0.1008**,三码占用 256/256/256,`K_eff` 22.19/2.84/1.85(σ²=1.0×Var(Z)),与 DRQ“先连续后离散”的设计一致。
- Stage3 `test_R@10 = 0.081180`,与旧版 0.081705 基本持平;作者对齐的 per-batch 更新没有改变下游结果。记录为一次单次运行,不重跑、不调参、不换种子。
- R2 已归档,Issue 关闭。
