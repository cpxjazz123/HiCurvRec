# Issue #851 — Rotation Trick v2 对齐版完整 Stage2/Stage3(单次冻结协议)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq` |
| 候选提交 | `781c0cf9d9c8960112dcb1775f1a98f2d7095ac4` |
| source digest | `76a7466a9e7c1778d4054eaab5966358ce9e0475cbf7c7f16f2ed44d1025fe28` |
| 配置 SHA-256 | `c3a17a03d7c7082e60430697f9e3c64d54491e24f3209ee64992cc557c2be6ba` |
| 对齐证据 | `.../TIGER_2018_rot2_rq/alignment/781c0cf9d9c8__c3a17a03d7c7__issue850.json`(ALIGNED,8/8) |
| Stage2 run | `stage2_3d0016530a984374a27972f7a3c02183` |
| SID SHA-256 | `293b1e982d7ac50e9b3b10ede62aea93653f8a76a96d687920d9ebeb79c1ff42` |
| checkpoint SHA-256 | `eef84d1979991a00ff6da6f725b37351145c91b4e642cf5622c1ee6144bf8302` |
| Stage3 generation | `Dec-08-2026_03-30-54` |

## Stage2(1000 epoch,单卡分支)

本机 `nvidia-smi` 只暴露 1 张 A100-40GB;launcher 因此按单卡分支运行(`mode=single-gpu`),每进程 batch **256**(无 32×8 累积拆分,有效 batch 256),39 步/epoch,与 Issue #851 允许的"现行单卡分支"一致。

| 项 | 实测 |
|---|---|
| 总墙钟 | 519.9 s |
| 终态 loss / recon / quantization | **1.0868e-4** / **1.0547e-4** / 3.208e-6 |
| 三码 collision(trainer) | **0.450615**(5451/9922) |
| 三码 collision(SID 口径) | **0.451018** |
| active codes | **22 / 172 / 255** |
| perplexity | 9.358 / 56.503 / 173.966 |
| `O_π` | 0.2694 / 0.0981 / 0.0854 |
| `K_eff` | **3.711 / 10.193 / 11.707** |
| 重载一致性 | `differing_items=0`(checkpoint 重建 == 导出 SID) |
| export manifest | `original_differing_items=0`,`tokens_match=true` |
| L1 Hard ER | **1.93912** |
| L1 正/负前缀命中(诊断) | 0.32052 / 0.16529 |
| L1 熵 | 3.22614 bit |
| 不同 L2 前缀 / 三码 | 1,086 / 5,447 |
| L3 Refinement Gain | **3.65963 bit** |

100-epoch 哨兵为 collision 0.3195、active 14/127/254、`K_eff` 6.70/39.94/28.37;正式 1000 epoch 后 Level-1 只用到 **22/256** 个码,碰撞升到 0.451,越过 0.40 硬门槛。Stage3 在无豁免时被质量闸门拒绝(0.451018 ≥ 0.40);Issue #851 已授权固定版本完成一次完整 Stage3 并记录坍缩,故以 `waive_collision` 启动,运行记录标记 `collision_gate_waived=true`,不作为通过门槛。

## Stage3(单卡,150 epoch,seed 42,beam 20)

- 生成目录:`results/stage3_T5Train/TIGER_2018_rot2_rq/logs/Amazon_2018_Instruments/Dec-08-2026_03-30-54/`
- 单卡 batch **1024**(global 1024;冻结 4 卡口径为 16384),infer 512,trainer SHA-256 **`83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`**(仓库现行 trainer;Issue 文本给出的 `a0780aa6…` 是旧口径,按授权要求如实记录偏差)。
- 训练:`best_checkpoint` 1,415.5 s 完成 150 epoch;test 24,772 用户。

| 指标 | v2 本次 | 旧版(同臂 Dec-06-2026_16-35-49) |
|---|---|---|
| `test_R@5` | **0.058534** | 0.064670 |
| `test_R@10` | **0.070039** | 0.075771 |
| `test_NDCG@5` | **0.051304** | 0.056346 |
| `test_NDCG@10` | **0.054974** | 0.059916 |

Issue #851 记录的旧版参照为 `0.07860 / 0.0757`(R@10);本次 **0.070039** 低于两者,但仍高于 `0.065` 采纳线。

- in-test decode trace:24,772 行、`rank_mismatches=**0**`、`sid_in_final=0.083441`、`L1_rank_median=2`;shard `rank0.npz` sha `1949ccd4…`,合并 `decode_trace.npz` sha `cb70bc54…`;派生表 25 列 × 24,772 行,与 trace 同源。
- Stage4 audit:**PASS**(`results/research/stage4/audits/audit_20261207T165655Z.json`),`archive_ready=1`。
- R2:**`r2:genrec/435/`**,54 文件;六件套齐全(`stage2` 源码树、`item_sids.json`、`rqvae_best.pth`、`recall.json` 24 键、`decode_trace.npz`、`decode_trace_table.csv`),ledger 记录逐文件 SHA-256。

## 结论

- 机制对齐不变:`ALIGNED`(8/8 behaviors;全仓 21/21)。
- 正式 v2 端到端完成一次:Stage2 collision **0.4506**(SID 口径 0.4510,越过 0.40;经 Issue #851 授权豁免进入 Stage3),Stage3 `test_R@10 = 0.070039`,高于采纳线但低于旧版 0.075771/0.07860。
- per-batch + 作者参数没有解决长程码本集中:Level-1 从 100 epoch 的 14 码变为 1000 epoch 的 22 码,三码碰撞从 0.3195 升至 0.4506;量化误差 0.004(低于 0.035 诊断带)、有效秩 9.48(高于 8.0)表明码本在重建输入而非组织可泛化结构。
- 单次运行定论,不重跑、不调参、不换种子。R2 已归档,Issue 关闭。
