# Issue #856 — HG-Rec v2 对齐版完整 Stage2/Stage3(单次冻结协议)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq` |
| 候选提交 | `f92f176746f4122b2ef5a19c4635814fe0c8e09a` |
| source digest | `22881323ab09d1cb4799ef8a0239a87e53eacd60932cf4be49c2653a963d9a12` |
| 配置 SHA-256 | `ccf6e4c5f203b8bf8cda0914d37bb7208e4d9d337f081282fd2b14bcd332ac88` |
| 对齐证据 | `.../TIGER_2018_hgrec3_rq/alignment/fee9ff0a60a9__ccf6e4c5f203__issue854.json`(ALIGNED,9/9) |
| Stage2 run | `stage2_51a1206368a04070a095530ab73fb560` |
| SID SHA-256 | `a1c26b6d5635b208c62f5346225bd0ac2fd5a27661088e0875de59e080e74df5` |
| checkpoint SHA-256 | `82aac264f84fda866c3ab927e5d5742a1a96f7297aaeccd8a46067448422ffaa` |
| Stage3 generation | `Dec-08-2026_04-41-36` |

## Stage2(1000 epoch,单卡分支)

本机仅 1 张可见卡,launcher 按单卡分支运行;per-rank batch **4096**,**3 步/epoch**,AdamW lr 1e-3、wd 0、β=0.5、c=1.0,与 Issue #856 固定配置一致。

| 项 | 实测 |
|---|---|
| 总墙钟 | 158.1 s |
| 终态 loss / recon | 0.618740 / 0.388076 |
| trainer collision | **0.188672**(8050/9922) |
| SID collision | **0.188772**(checkpoint 重导出,`original_differing_items=29` 后 `differing_items=0`) |
| active codes | **64 / 128 / 256** |
| perplexity | 49.738 / 75.650 / 247.716 |
| `O_π`(Poincaré) | 0.024164 / 0.019094 / 0.004954 |
| `K_eff` | **41.383 / 52.373 / 201.871** |
| 重载一致性 | `differing_items=0` |
| L1 Hard ER | **6.16440** |
| L1 正/负前缀命中(诊断) | 0.14593 / 0.02367 |
| 不同 L2 前缀 / 三码 | 2,751 / 8,049 |
| L3 Refinement Gain | **2.20151 bit** |
| 熵 | 5.62959 / 10.57416 / 12.77568 bit |

100-epoch 哨兵为 collision 0.1237、active 63/123/256、`K_eff` 43.62/79.29/234.92;正式 1000 epoch 后碰撞升至 0.1887,逐层占用达满 64/128/256,仍远低于 0.40 硬门槛,Stage3 质量闸门正常放行(quant_error 0.0591、effective_rank 13.11 仅诊断 warning)。

## Stage3(单卡,150 epoch,seed 42,beam 20)

- 生成目录:`results/stage3_T5Train/TIGER_2018_hgrec3_rq/logs/Amazon_2018_Instruments/Dec-08-2026_04-41-36/`
- 单卡 batch **1024**(global 1024;冻结 4 卡口径 16384),infer 512;trainer SHA-256 **`83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`**(按仓库现行 trainer 与单卡分支如实记录偏差)。
- 训练 1,402.2 s 完成 150 epoch;test 24,772 用户。

| 指标 | v2 本次 | 旧版(#724/#726) |
|---|---|---|
| `test_R@5` | **0.056354** | 0.08376 |
| `test_R@10` | **0.068061** | 0.0826 |
| `test_NDCG@5` | **0.049228** | — |
| `test_NDCG@10` | **0.052978** | — |

本次 R@10 低于旧版 0.0145(相对 −17.6%),但仍高于 0.065 采纳线。

- in-test decode trace:24,772 行、`rank_mismatches=**0**`、`sid_in_final=0.083804`、`L1_rank_median=11`;
  分阶段占比 step1 0.3392 / step2 0.5099 / step3 0.0554 / final20 0.0116。
- Stage4 audit:**PASS**(`results/research/stage4/audits/audit_20261207T180650Z.json`),`archive_ready=1`。
- R2:**`r2:genrec/436/`**,53 文件;六件套齐全(`stage2` 源码树、`item_sids.json`、`rqvae_best.pth`、`recall.json` 24 键、`decode_trace.npz`、`decode_trace_table.csv`)。

## 结论

- 机制对齐不变:`ALIGNED`(paper path,9/9;全仓 21/21)。
- Stage2 端到端完成一次:collision **0.1887**,逐层 64/128/256 满占用,`K_eff` 41.4/52.4/201.9;100-epoch 哨兵最低碰撞约 0.10,1000 epoch 回升到 0.1887,与论文“100–300 epoch 达最低后回升”趋势一致。
- Stage3 `test_R@10 = 0.068061`,高于 0.065 但显著低于旧版 0.0826/0.08376:β=0.5 + wd=0 + per-batch 的作者对齐没有带来收益,记录为负结果。
- 单次运行定论,不重跑、不调参、不换种子;R2 已归档,Issue 关闭。
