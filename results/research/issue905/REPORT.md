# Issue #905 REPORT — K_geo v30 全链(Stage2 → Stage3 → Stage4 → R2)

## 身份

| 项 | 值 |
|---|---|
| Issue | #905(锁定 SHA `45a7ad236f`) |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v30_rq/`(相对锁 SHA 仅新增 `target_identity.json`) |
| Stage2 run | `stage2_e44358ca9b66425f9af245ec46ddb58d` |
| Stage3 generation | `.../TIGER_2018_graphwedge_geokernel_v30_rq/logs/Amazon_2018_Instruments/Dec-08-2026_10-56-35` |
| SID sha256 | `57d64c4231ad92b27a518a5fa284f5c8aa483913f40788c08031cddb25c6c59e` |
| Stage3 checkpoint sha256 | `5aefe1c352e4041b5913c5a6f51cab744e1fd03110a44793586694fb21e1e85a` |
| archive_binding sha256 | `9262907def608025ce63ba8d9fee9a0f9d388f9bbaac99fbb402d566c4188d97` |
| Stage4 audit | `audit_20261208T000615Z.json`:PASS / archive_ready / issues=[] |
| R2 | `r2:genrec/442/`(52 文件) |

## 机制

v28 的 `1-r` 非负模长评分 + 稳峰强阻尼端帽:`cp=1.85+0.35·tanh(aniso)`、`cn=2.60+1.60·nm`;
目标核权 min 0.3441 / q50 1.0 / max 1.6813 / mean 0.94247;`c` 仅来自 issue572 冻结校准(`28750276…`)。

## Stage2

- 4 卡 DDP、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42、KMeans 42;48.43 s。
- SID:`l1_hard_er 21.4772`(该系列最高);collision `0.975610/0.342874/0.039206`;占用 `242/256/256`;
  P `0.126191`、N `0.005876`;conditional enrichment `2.4635` bits;L3 refinement gain `0.8164` bits。
- 准入:`allow=true`,quant `0.126004`,effective rank `10.7292`(warnings only)。

## Stage3

| 指标 | 值 |
|---|---|
| n_eval / beam / epochs | 24,772 / 20 / 150 |
| hits@10 | **2,515**(R@10 `0.101526`) |
| hits@5 | 2,020(R@5 `0.081544`) |
| nDCG@10 / @5 | `0.075576` / `0.069133` |
| 首失 L1 / L2 / L3 / full | 12,019 / 8,030 / 1,449 / 759 |
| 条件 L2\|L1 / L3\|L2 | `0.370344` / `0.693203` |
| 零命中 L1 / L2 / L3 / full | `0.485185` / `0.809341` / `0.867835` / `0.898474` |
| rank_mismatches | 0 |

## 对照(同 24,772 行)

| arm | hits | R@10 | Δ vs v30 | gained/lost | L1首失 | L2首失 | L3首失 | full首失 | L2\|L1 | L3\|L2 | er |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v30 #905 | 2,515 | 0.1015 | 0 | — | 12,019 | 8,030 | 1,449 | 759 | 0.3703 | 0.6932 | 21.477 |
| v29 #903 | 2,402 | 0.0970 | +113 | 482/369 | 12,512 | 7,904 | 1,195 | 759 | 0.3553 | 0.7257 | 17.710 |
| v28 #901 | 2,573 | 0.1039 | -58 | 384/442 | 11,795 | 8,270 | 1,333 | 801 | 0.3627 | 0.7168 | 20.561 |
| v27 #898 | 2,537 | 0.1024 | -22 | 421/443 | 12,038 | 8,056 | 1,341 | 800 | 0.3674 | 0.7133 | 20.336 |
| v22 #836 | 2,497 | 0.1008 | +18 | 448/430 | 12,474 | 7,727 | 1,268 | 806 | 0.3717 | 0.7226 | — |
| baseline #501 | 2,451 | 0.0989 | +64 | 493/429 | 12,807 | 7,965 | 887 | 662 | 0.3343 | 0.7782 | — |
| expert #604 | 2,611 | 0.1054 | -96 | 379/475 | 12,202 | 7,903 | 1,297 | 759 | 0.3713 | 0.7221 | — |
| expert #579 | 2,610 | 0.1054 | -95 | 406/501 | 12,254 | 7,808 | 1,386 | 714 | 0.3763 | 0.7057 | — |
| base_rq | 2,093 | 0.0845 | +422 | 959/537 | 13,845 | 7,484 | 718 | 632 | 0.3151 | 0.7915 | — |
| R2 163 | 2,550 | 0.1029 | -35 | 450/485 | 12,318 | 8,108 | 1,038 | 758 | 0.3490 | 0.7612 | — |
| R2 123 | 2,566 | 0.1036 | -51 | 675/726 | 12,117 | 8,353 | 995 | 741 | 0.3399 | 0.7687 | — |

## 协议与锁

- Stage3 协议:`NUM_EPOCHS=150`、`NO_EVAL=True`、`SKIP_TEST=False`、`SEED=42`、`BEAM_SIZE=20`;
  `batch_size 1024/process`、global 4096、world 4;同轮 in-test trace,未 replay。
- 锁定文件零 diff;`target_identity.json` 为侧车(sha `58fc9996…`)。
- 无消融、无调参、无第二 seed;单次正式运行。

## 证据

`results/research/issue905/`(CONTRACT/RUN_LOG/TARGET_AUDIT/STAGE2_METRICS/SID_ADMISSION/
STAGE3_ANALYSIS/STAGE4_COMPARE 与全部命令日志);R2 `r2:genrec/442/`。
