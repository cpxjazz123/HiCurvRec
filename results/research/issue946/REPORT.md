# Issue #946 — R3-VAE v2 单次完整 Stage2 / Stage3 实跑（已知三码坍缩）

## 结论

完成 R3-VAE v2 单次 1000-epoch Stage2 与 150-epoch Stage3；Stage3 在
**collision waiver** 下运行，Stage4 **PASS**，六件套归档
**`r2:genrec/466/`**。`test_R@10 = 0.075367 > 0.065`，但三码仍高度冲突。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_f7c03d3ee48649a593e5f2509ba8d237` |
| Stage2 预算 | 1000 epoch，单卡 global 4096，seed 42，1380.3 s |
| SID SHA | `faa7ce7f894438f27eabbb0720cd15704c43eaec1e0d05daa076419d077e6ee8` |
| Stage3 generation | `Dec-09-2026_03-43-47` |
| `test_R@10` | **0.075367** |
| `test_R@5` | 0.060835 |
| `NDCG@5` / `NDCG@10` | 0.051400 / 0.056081 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/466/`**，47 files |

## Stage2 实测

| 项 | 值 |
|---|---|
| 更新步频 | 每 mini-batch 1 次；3 steps/epoch；schedule 3000 |
| optimizer | AdamW，lr 5e-4，wd 1e-5 |
| final raw collision | **0.832897**（1660/9922 unique） |
| export collision | 0.832897 |
| raw / export occupancy | **[67, 63, 74] / [67, 63, 74]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 3.510014 |
| L1 positive hit / negative hit | 0.114969 / 0.032754 |
| L3 refinement gain | 1.731119 bits |

epoch ≥ 200 的 collision：

| epoch | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| collision | .9592 | .9326 | .9109 | .8925 | .8622 | .8462 | .8411 | .8350 | .8327 |

坍缩从 1-epoch 起就存在，1000 epoch 内持续缓慢改善但未过 0.40；
按 Issue 要求如实记录，未调参、未换 seed、未重跑。

## Stage3 实测

- 150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- `collision_gate_waived=true`；入场诊断 `quant_error=1.454`、
  `effective_rank=1.702`、collision 0.8329。
- checkpoint SHA `317e8c0d…`，trainer SHA `83618216…`。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `466`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与对照

- 三码坍缩（occupancy [67,63,74]）与 v1 的 `0.8729` 同量级；本次
  `0.8329` 略低，但仍远超 0.40，按 Issue 记录为已知失败模式。
- v1 R@10 0.07759；v2 本次 0.075367，差异只作实验记录。
- Stage3 单卡 batch 1024 与论文未披露的 scheduler/clip 均按锁定版本保留。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq/tests -q`：**32 passed**
- `audit_ten.py`：R3-VAE `ALIGNED`（warning 为已知坍缩），全仓 22/22
- Stage4：PASS
- 未调参、未换 seed、未重跑
