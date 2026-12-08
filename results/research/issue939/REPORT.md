# Issue #939 — GRIT-VQ v2 单次完整 Stage2 / Stage3 实跑

## 结论

锁定提交 `c7546a17a522829a6702e0df2c3c954bff8986e4`、配置 SHA
`1dd94f90251c…` 的 GRIT-VQ v2 完成单次 1000-epoch Stage2 与 150-epoch
Stage3；Stage4 **PASS**，六件套归档 **`r2:genrec/455/`**。
`test_R@10 = 0.080615 > 0.065`。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_e8590524e85b4294b6c063a38f3c2937` |
| Stage2 预算 | 1000 epoch，单卡 global 4096，seed 42，111.5 s |
| Stage2 版本 | commit `c7546a17a5`，config `1dd94f90251c` |
| SID SHA | `cf152a842bc56e5cf54f880e8cd00065939d47e21db6cdf3e1b295dd49ccdee2` |
| Stage3 generation | `Dec-08-2026_23-04-49` |
| `test_R@10` | **0.080615** |
| `test_R@5` | 0.066285 |
| `NDCG@5` / `NDCG@10` | 0.057598 / 0.062216 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/455/`**，50 files |

## Stage2 实测

| 项 | 值 |
|---|---|
| 更新步频 | 每 mini-batch 1 次；3 steps/epoch；total 3000；warmup 150 |
| optimizer | Adam：M=1e-3、W=2e-3、E/encoder/decoder=5e-4；wd=1e-4 |
| 谱裁剪 | 2.0；W 保留 identity 初始化 |
| 重建 | 逐商品坐标平方 L2（Eq. 5a） |
| 联合训练保障 | usage floor `λ_u=5e-4, τ_u=1/K`；每步 dead-code reset |
| final raw collision | **0.197944**（7959/9922 unique） |
| export collision | 0（9922/9922 unique） |
| raw / export occupancy | **[255, 254, 256] / [255, 254, 256]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 8.072784 |
| L1 positive hit / negative hit | 0.070725 / 0.008761 |
| L3 refinement gain | 1.612155 bits |

epoch ≥ 200 的 raw 三码 collision（每 50 epoch）：

| epoch | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 | 750 | 800 | 850 | 900 | 950 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| collision | .2486 | .1552 | .1655 | .1398 | .1285 | .1682 | .1543 | .2116 | .1560 | .1800 | .1707 | .1501 | .1893 | .1641 | .1640 | .1432 | .1978 |

全程 < 0.40，无机制坍缩；末段在 0.13–0.25 间波动。100-epoch
哨兵的 collision 0.6035 在正式训练中被后续 900 epoch 拉低到 0.198，
与 Issue 的人工确认一致。

## Stage3 实测

- 150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- checkpoint SHA `e1473398…`，trainer SHA `83618216…`，SID SHA `cf152a84…`。
- 同轮写出 `decode_trace.npz`、shards/manifest 与派生表。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `455`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与口径差异

- Stage3 入场诊断：`quant_error=2.982` 高于 0.100 仅告警（GRIT 的码向量是
  单位方向，量化误差与欧氏 RQ 不可直接比）；`effective_rank=5.30` 在限内，
  `collision=0.1979` 通过 0.40 硬门槛。
- `rank=8`（论文 tokenizer 用 32）、batch 4096（论文 512）与 Stage3 单卡
  batch 1024 均按锁定版本保留，并已在 `parameter_alignment` 登记。
- v1 GRIT 旧全量 `test_R@10=0.08615`、`l3_collision=0.7958`；v2 本次为
  `0.080615` / `0.19794`，码本冲突显著下降，R@10 略低；不据此反推机制缺陷。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/tests -q`：17 passed
- `audit_ten.py`：GRIT `ALIGNED`，全仓 22/22 ALIGNED
- Stage4：PASS
- 未调参、未换 seed、未重跑
