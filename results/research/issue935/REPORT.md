# Issue #935 — QuaSID v2 单次完整 Stage2 / Stage3 实跑

## 结论

锁定提交 `355c698b77e7f6dc1c02c9cc8c5c042041734b85`、配置 SHA
`3bfe52a3ba52…` 的 QuaSID v2 完成单次 1000-epoch Stage2 与 150-epoch
Stage3；Stage4 **PASS**，六件套归档 **`r2:genrec/452/`**。
`test_R@10 = 0.069797 > 0.065`。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_c901fff98b5c4ab186e9841b6ee0a382` |
| Stage2 预算 | 1000 epoch，单卡 global 4096，seed 42，129.6 s |
| Stage2 版本 | commit `355c698b77`，config `3bfe52a3ba52` |
| SID SHA | `555637e34893274f9a8f090e6324c7ce1f931164d0e7b7e183aebd4eafa3302f` |
| Stage3 generation | `Dec-08-2026_21-50-55` |
| `test_R@10` | **0.069797** |
| `test_R@5` | 0.057686 |
| `NDCG@5` / `NDCG@10` | 0.049578 / 0.053477 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/452/`**，55 files |

## Stage2 实测

| 项 | 值 |
|---|---|
| 更新步频 | 每 mini-batch 1 次；3 steps/epoch；total 3000；warmup 150 |
| optimizer | Adam，lr 3e-4，wd 1e-5 |
| pair batch | 每 step 重采样 2048（seed=(epoch, step)） |
| final raw collision | **0.089901**（9030/9922 unique） |
| export collision | 0（9922/9922 unique） |
| raw / export occupancy | **[256, 256, 256] / [256, 256, 256]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 13.6144 |
| L1 positive hit / negative hit | 0.083885 / 0.006161 |
| L3 refinement gain | 0.953522 bits |

epoch ≥ 200 的 raw 三码 collision（每 50 epoch）：

| epoch | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 | 750 | 800 | 850 | 900 | 950 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| collision | .0538 | .0616 | .0838 | .0646 | .0686 | .0650 | .0740 | .0785 | .0749 | .0795 | .0795 | .0791 | .0879 | .0914 | .0860 | .0886 | .0899 |

无坍缩：collision 始终 < 0.40；最终 raw 逐层占用均为 256/256/256。
训练损失（epoch 1000）：recon 0.0743、quant 0.0817、L_cl 0.6949、L_HaMR 0.0385。

## Stage3 实测

- 协议：150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- checkpoint SHA `8ce2d6a6…`，trainer SHA `83618216…`，SID SHA `555637e3…`。
- 同轮写出 `decode_trace.npz`、shards/manifest 与派生表。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `452`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与口径差异（如实记录）

- 50-epoch 哨兵的 `K_eff(L2)=2.73` 接近低位但仍 >1.1；正式 Stage2 的
  raw/export 逐层占用均为 256，未出现坍缩。
- pair batch 2048 是论文 `B=256` 的 8 倍，InfoNCE 负例数与 HaMR 均值基数
  随之上移；这是已登记的 `approximate_adaptation`。
- v1（同一 ARM 旧实现）`test_R@10 = 0.0962`；v2 为 0.069797。差异同时来自
  per-batch Adam/3e-4、pair batch 步频与 Stage3 单卡 batch 1024 口径，
  不据此反推机制缺陷。
- Stage3 单卡 batch 1024 相对原协议四卡 4096 的偏差按冻结协议保留。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/tests -q`：46 passed
- `audit_ten.py`：QuaSID `ALIGNED`（22/22 全仓）
- Stage4：PASS
- 未调参、未换 seed、未重跑
