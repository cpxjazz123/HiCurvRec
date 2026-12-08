# Issue #944 — DRQ v2 单次完整 Stage2 / Stage3 实跑

## 结论

完成 DRQ (base DRQ-VAE) 单次 1000-epoch Stage2、终点残差 K-Means refit
与 150-epoch Stage3；Stage4 **PASS**，六件套归档 **`r2:genrec/461/`**。
`test_R@10 = 0.070886 > 0.065`。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_cd4a04ea58334cb1a4677880f1eac114` |
| Stage2 预算 | 1000 epoch，单卡 batch 4096，seed 42，85.3 s |
| SID SHA | `1cb627bb9dae8f758b6e262c61502266e5efb49ec0afeac70529d1b563de6767` |
| Stage3 generation | `Dec-09-2026_01-49-18` |
| `test_R@10` | **0.070886** |
| `test_R@5` | 0.058695 |
| `NDCG@5` / `NDCG@10` | 0.051080 / 0.054989 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/461/`**，48 files |

## Stage2 实测

| 项 | 值 |
|---|---|
| 更新步频 | 每 mini-batch 1 次；3 steps/epoch；schedule 3000 |
| optimizer | AdamW，lr 1e-3，wd 1e-4 |
| RQ/STE | `rq_zero_grad=true`、`rq_unchanged=true`（Stage 1 连续重建后再 refit） |
| **pre-refit** final collision | **0.984479**（154/9922 unique） |
| **post-refit** raw/export collision | **0.100887**（8921/9922 unique） |
| raw / export occupancy | **[256, 256, 256] / [256, 256, 256]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 9.874798 |
| L1 positive hit / negative hit | 0.077386 / 0.007837 |
| L3 refinement gain | 0.950693 bits |

refit 前按 epoch（每 50）的 collision 稳定在 0.982–0.985；训练终点
`residual_kmeans_refit` 后降到 **0.100887**，未出现 refit 后坍缩。

## Stage3 实测

- 150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- 入场诊断：`collision=0.1009` 通过 0.40；`quant_error=0.1135` 略高于
  0.100 仅告警；`effective_rank=4.96` 在限内。
- checkpoint SHA `a86f2056…`，trainer SHA `83618216…`。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `461`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与口径差异

- 训练终点 refit 后的 collision 0.1009 高于 100-epoch 哨兵的 0.0814，
  但仍远低于 0.40；按 Issue 要求只记录，不调参、不重跑。
- 码本 `K=4096→256`、未披露的 batch/lr/optimizer 与
  Stage3 单卡 batch 1024 均按锁定版本保留，并登记为
  `approximate_adaptation`。
- v1 DRQ-K `test_R@10=0.07993`；v2 本次 0.070886，差异只作实验记录。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/tests -q`：**25 passed**
- `audit_ten.py`：DRQ `ALIGNED`，全仓 22/22
- Stage4：PASS
- 未调参、未换 seed、未重跑
