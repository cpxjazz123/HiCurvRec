# Issue #941 — QINCo v2 单次完整 Stage2 / Stage3 实跑（已知坍缩）

## 结论

锁定 QINCo v2 版本完成单次 1000-epoch Stage2 与 150-epoch Stage3；
Stage3 在 **collision waiver** 下运行，Stage4 **PASS**，六件套归档
**`r2:genrec/457/`**。`test_R@10 = 0.079162 > 0.065`，但码本仍严重坍缩。

| 项 | 值 |
|---|---|
| Stage2 run | `stage2_caac5a95cd4e461b95a6ba106bd83d0b` |
| Stage2 预算 | 1000 epoch，单卡 batch 1024，seed 42，213.4 s |
| 源码 | `b46f744492ca2d9f541395da2764d4ea09d5b391`（Issue 锁定 `dffd8046` + guard 最小修复） |
| 配置 SHA | `61525686d2c9f97673cd430a67d2a4e10b4f7bdf92918aa9bd9ef56a944865a6` |
| SID SHA | `445bcd4005e95f1cac12e7249c596ac69f7415d386660b9cbedfea172384046d` |
| Stage3 generation | `Dec-09-2026_00-26-18` |
| `test_R@10` | **0.079162** |
| `test_R@5` | 0.067415 |
| `NDCG@5` / `NDCG@10` | 0.060329 / 0.064079 |
| n_eval | 24,772 |
| Stage4 | **PASS**，archive_ready |
| R2 | **`r2:genrec/457/`**，57 files |

## 最小修复（guard → warning）

Issue 锁定版本的 trainer 在 epoch 100 触发硬 guard：

```
RuntimeError: QINCo SID degenerated: per-level unique codes [2, 3, 11]
```

Issue #941 已明确记录该坍缩并授权**单次完整实跑**，因此把训练与导出两处
`min(unique) <= 2` 的 `raise` 改为 `is_degenerate()` 警告并写入
`degeneration_warning` 指标，导出仍执行唯一化扩展。未改机制数学、配置、
seed 或 epoch；`tests/test_degeneration_warning.py` 锁定谓词，34 tests pass。

## Stage2 实测（已知坍缩）

| 项 | 值 |
|---|---|
| 更新步频 | 9 steps/epoch，total 9000，每 batch step |
| optimizer | Adam，lr 1e-4，wd 0，reduce_lr_plateau |
| final raw collision | **0.998387**（15/9922 unique 三码） |
| raw / export 逐层占用 | **[3, 6, 12] / [3, 6, 12]** |
| checkpoint 重载 | **0 / 9922** |
| L1 Hard ER | 1.000544 |
| L1 positive hit / negative hit | 0.999233 / 0.998690 |

epoch ≥ 200 的 raw 三码 collision：

| epoch | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 | 650 | 700 | 750 | 800 | 850 | 900 | 950 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| collision | .9983 | .9984 | .9985 | .9985 | .9985 | .9985 | .9985 | .9985 | .9984 | .9984 | .9985 | .9985 | .9985 | .9985 | .9985 | .9984 | .9984 |
| unique | 17 | 16 | 15 | 15 | 15 | 15 | 15 | 15 | 16 | 16 | 15 | 15 | 15 | 15 | 15 | 16 | 16 |

坍缩从 1-epoch 起就存在，1000 epoch 内没有恢复；按 Issue 要求如实记录，
未调参、未换 seed、未重跑。

## Stage3 / Stage4 / R2

- 协议：150 epoch、beam 20、seed 42、`NO_EVAL=True`、`SKIP_TEST=False`；
  单卡 batch 1024 / infer 512（参考四卡 global 4096 口径，偏差如实记录）。
- `collision_gate_waived=true`；入场诊断 `quant_error=7.724`、
  `effective_rank=1.654`、collision 0.9984。
- checkpoint SHA `3f37df1a…`，trainer SHA `83618216…`。
- Stage4：PASS 1 / FAIL 0 / INCOMPLETE 0。
- R2 `457`：Stage2 源码、`item_sids.json`、`rqvae_best.pth`、`recall.json`
  (24 keys)、`decode_trace.npz`、`decode_trace_table.csv`。

## 风险与对照

- 三码占用 [3,6,12] 是已知 QINCo 失败模式；v1 waived collision 0.9985、
  `test_R@10=0.08356`；v2 本次 0.9984 / 0.079162，仍低于 0.0845 基线。
- `rank/层数/码本` 等机制参数未改；只把已知坍缩的 abort guard 降级为记录，
  以完成 Issue 授权的单次实跑。
- 结论只作为实验记录，不据此调参或重跑。

## 验证

- `pytest stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq/tests -q`：**34 passed**
- `audit_ten.py`：QINCo `ALIGNED`（v2 证据，warning 为已知坍缩），全仓 22/22
- Stage4：PASS
- 未调参、未多种子、未重跑
