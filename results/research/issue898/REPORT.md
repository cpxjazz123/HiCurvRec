# Issue #898 REPORT — K_geo v27 第二段全链实跑

## 1. 执行

1. 校验锁定 SHA `c564e27248` 与工作树：五个机制文件、`model/*.py` 零 diff；仅新增 `target_identity.json` 侧车（Stage4 目标声明）。
2. `scripts/build_target_v27.py` 生成 v27 coords/identity（`50f7af60…`/`982aabc0…`）。
3. `stage2_start`：4 卡 DDP、per-rank 1024、global 4096、1000 epochs、seed 42；Stage2 wall 49.6 s；
   SID SHA `8e2bd201…`，三层碰撞 0.9759/0.3635/0.03991，`l1_hard_er=20.3362`。
4. 既有 SID 闸门：`allow=true`（collision 0.03991，quant 0.122，rank 10.877）。
5. `stage3_start`：4 卡 DDP、per-rank 1024、150 epochs、seed 42、beam 20；同轮 in-test trace；
   wall 470.6 s；R@10 0.102414（2,537 hits），checkpoint `97de0c22…`，`rank_mismatches=0`。
6. `stage4_audit`：PASS、archive_ready=true、issues=[]；R2 上传 `r2:genrec/438/`（51 文件，六件套齐全）。
7. 复算对照：从各 generation 的 `decode_trace.npz` 重算 hits/首失/条件/零命中，并按 `global_row` 配对。

## 2. 结果

| 指标 | v27 |
|---|---:|
| hits@10 | 2,537 |
| Recall@10 | 0.102414 |
| Recall@5 | 0.081019 |
| NDCG@10 | 0.075896 |
| 首失 L1/L2/L3/full | 12,038 / 8,056 / 1,341 / 800 |
| 条件 L2\|L1 / L3\|L2 | 0.367363 / 0.713339 |
| 零命中 L1/L2/L3/full | 0.485952 / 0.811158 / 0.865291 / 0.897586 |
| l1_hard_er | 20.3362 |

配对：+86 vs 2,451 baseline；+40 vs 2,497 v22；−74 vs 2,611 #604；−73 vs 2,610 #579；
+444 vs 2,093 base_rq；−13 vs 2,550 R2 163；−29 vs 2,566 R2 123。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `build_target_v27.py` | target/identity | 16.4 s |
| `stage2_start`（含 smoke+1000 epochs） | completed | 49.6 s train |
| `sid_quality` | allow | 4.0 s |
| `stage3_start`（150 epochs + final test） | finished | 470.6 s |
| `stage4_audit` | PASS | ~20 s |
| `upload_stage3.py ... --generation Amazon_2018_Instruments/Dec-08-2026_09-04-36` | r2:genrec/438 | 21.3 s |

## 4. 证据

- `TARGET_AUDIT.json`、`STAGE2_METRICS.json`、`SID_ADMISSION.json`、`TEST_FINAL.json`、
  `STAGE3_ANALYSIS.json`、`STAGE4_AUDIT.json`、`RESULTS.json`、`R2_UPLOAD.log`。
- Stage2 run：`results/stage2_RQ-VAE/_runs/stage2_8edb83a8f09d46609a5b2c0009481ccd/TIGER_2018_graphwedge_geokernel_v27_rq/result/`。
- Stage3 run：`results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v27_rq/logs/Amazon_2018_Instruments/Dec-08-2026_09-04-36/`。
- R2：`r2:genrec/438/`；ledger `results/research/issue139/r2_ledger.json`。

## 5. 限制

- 仅一次正式运行（§19g），未做消融/调参/多种子。
- 结果低于最强参照 #604/#579，结论只陈述实测，不外推。
