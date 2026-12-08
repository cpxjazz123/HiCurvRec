# Issue #942 — HG-Rec v2 单次完整 Stage2 / Stage3 实跑

## 结论

锁定提交 `f92f176746f4122b2ef5a19c4635814fe0c8e09a`、配置 SHA
`ccf6e4c5f203…` 的 HG-Rec v2 完成单次 1000-epoch Stage2 与 150-epoch
Stage3；Stage4 **PASS**，六件套归档 **`r2:genrec/460/`**。
`test_R@10 = 0.090182 > 0.065`，也高于 0.0845 参照。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_54833fa6bb724913bf7b63e7a26d3e6c` |
| Stage2 预算 | 1000 epoch，单卡 global 4096，seed 42，184.6 s |
| SID SHA | `65b0d9363cd1874a2e855ff7e663fda25f48966a1a6fe6b609d27f98df464d32` |
| Stage3 generation | `Dec-09-2026_01-06-57` |
| `test_R@10` | **0.090182** |
| `test_R@5` | 0.074681 |
| `NDCG@5` / `NDCG@10` | 0.064099 / 0.069073 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/460/`**，53 files |

## Stage2 实测

| 项 | 值 |
|---|---|
| 更新步频 | 每 mini-batch 1 次；3 steps/epoch；total 3000；warmup 150 |
| optimizer | AdamW，lr 1e-3，wd 0，beta 0.5 |
| 码本 | [64, 128, 256]，dim 32，双曲曲率 1.0 |
| final raw collision | **0.184035**（8094/9922 unique） |
| export collision | 0（9922/9922 unique） |
| raw / export occupancy | **[64, 128, 256] / [64, 128, 256]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 6.266876 |
| L1 positive hit / negative hit | 0.151179 / 0.024123 |
| L3 refinement gain | 2.617607 bits |

epoch ≥ 200 的 raw 三码 collision：

| epoch | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 | 750 | 800 | 850 | 900 | 950 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| collision | .1475 | .1620 | .1611 | .1702 | .1705 | .1739 | .1753 | .1797 | .1767 | .1815 | .1847 | .1860 | .1844 | .1907 | .1903 | .1857 | .1842 |

全程 < 0.40，无机制坍缩。

## Stage3 实测

- 150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- checkpoint SHA `663b99df…`，trainer SHA `83618216…`。
- 同轮写出 `decode_trace.npz`、shards/manifest 与派生表。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `460`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与口径差异

- Stage3 入场诊断：`quant_error=0.0585` 在 0.035–0.100 带内；
  `effective_rank=12.76` 高于 8.0 仅告警；`collision=0.1840` 通过 0.40 门槛。
- 论文未披露 batch/scheduler/clip；本树保留框架值并在
  `parameter_alignment` 登记为 `approximate_adaptation`。
- Stage3 单卡 batch 1024 相对原协议四卡 4096 的偏差按冻结协议保留。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq/tests -q`：**33 passed**
- `audit_ten.py`：HG-Rec `ALIGNED`，全仓 22/22
- Stage4：PASS
- 未调参、未换 seed、未重跑
