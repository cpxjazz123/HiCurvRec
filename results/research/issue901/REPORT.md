# Issue #901 REPORT — K_geo v28 第二段全链实跑

## 1. 执行

1. 校验锁定 SHA `7e5d0decac`：五个机制文件、`model/*.py` 零 diff；仅新增 `target_identity.json` 侧车。
2. `scripts/build_target_v28.py` 生成 v28 coords/identity（`c5554e3c…`/`0cfb39ae…`）。
3. `stage2_start`：4 卡 DDP、per-rank 1024、global 4096、1000 epochs、seed 42；训练 51.1 s；
   SID SHA `844b2b3a…`，三层碰撞 0.9752/0.3581/0.036686，`l1_hard_er=20.5609`。
4. 既有 SID 闸门：`allow=true`（collision 0.036686，quant 0.1253，rank 10.868）。
5. `stage3_start`：4 卡 DDP、per-rank 1024、150 epochs、seed 42、beam 20；同轮 in-test trace；
   训练 454.4 s；R@10 0.103867（2,573 hits），checkpoint `68a1eb21…`，`rank_mismatches=0`。
6. `stage4_audit`：PASS、archive_ready=true、issues=[]；R2 上传 `r2:genrec/440/`（52 文件，六件套齐全）。
7. 复算对照：从各 generation 的 `decode_trace.npz` 重算 hits/首失/条件/零命中，并按 `global_row` 配对。

## 2. 结果

| 指标 | v28 |
|---|---:|
| hits@10 | 2,573 |
| Recall@10 | 0.103867 |
| Recall@5 | 0.081826 |
| NDCG@10 | 0.076143 |
| 首失 L1/L2/L3/full | 11,795 / 8,270 / 1,333 / 801 |
| 条件 L2\|L1 / L3\|L2 | 0.362719 / 0.716805 |
| 零命中 L1/L2/L3/full | 0.476142 / 0.809987 / 0.863798 / 0.896133 |
| l1_hard_er | 20.5609 |

配对：+122 vs 2,451；+76 vs 2,497；+36 vs 2,537；−38 vs 2,611；−37 vs 2,610；+480 vs 2,093；
+23 vs 2,550；+7 vs 2,566。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `build_target_v28.py` | target/identity | 11.7 s |
| `stage2_start`（含 smoke+1000 epochs） | completed | 51.1 s train |
| `sid_quality` | allow | 4.0 s |
| `stage3_start`（150 epochs + final test） | finished | 454.4 s train + ~90 s test |
| `stage4_audit` | PASS | ~20 s |
| `upload_stage3.py ... --generation Amazon_2018_Instruments/Dec-08-2026_09-39-37` | r2:genrec/440 | 21.6 s |

## 4. 证据

- `TARGET_AUDIT.json`、`STAGE2_METRICS.json`、`SID_ADMISSION.json`、`TEST_FINAL.json`、
  `STAGE3_ANALYSIS.json`、`STAGE4_AUDIT.json`、`RESULTS.json`、`R2_UPLOAD.log`。
- Stage2 run：`results/stage2_RQ-VAE/_runs/stage2_fb57b8ab69d54f9ba8868dd12d80a7ff/TIGER_2018_graphwedge_geokernel_v28_rq/result/`。
- Stage3 run：`results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v28_rq/logs/Amazon_2018_Instruments/Dec-08-2026_09-39-37/`。
- R2：`r2:genrec/440/`；ledger `results/research/issue139/r2_ledger.json`。

## 5. 限制

- 仅一次正式运行（§19g），未做消融/调参/多种子。
- 结果仍低于 #604/#579（38/37 hits），结论只陈述实测，不外推。
