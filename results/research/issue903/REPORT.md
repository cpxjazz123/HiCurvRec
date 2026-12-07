# Issue #903 REPORT — K_geo v29 全链(Stage2 → Stage3 → Stage4 → R2)

## 1. 身份

| 项 | 值 |
|---|---|
| Issue | #903(锁定 SHA `5d20730d4e`) |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq/`(相对锁 SHA 仅新增 `target_identity.json`) |
| Stage2 run | `stage2_27fcb23a43a942c9bc511ce07b433a7a` |
| Stage3 generation | `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v29_rq/logs/Amazon_2018_Instruments/Dec-08-2026_10-12-42` |
| SID sha256 | `896ee09632078bd8b93b1a9df6db81374b862939a2482b17ef146a0c201cec40` |
| Stage3 checkpoint sha256 | `b87e611e27895d2b88b1c54bbae76e34fae61faebfe153a81a1ffe16e017fa2a` |
| archive_binding sha256 | `f622092c24ec5b65d9ae77d5f84c30730a17624fd04a48a3466552971ea9e23b` |
| Stage4 audit | `results/research/stage4/audits/audit_20261207T233112Z.json`:PASS / archive_ready / issues=[] |
| R2 | `r2:genrec/441/`(52 文件) |

## 2. 机制

`phi_r = 0.5·log((1+τ)/(r+τ))`,τ=0.1;`s_abs/s_global/s_local` 全用对数比值;`w_loc=|c|/Σ|c|`;
`cap_pos = 2.0 + 0.5·tanh(aniso)`;`c` 仅来自 issue572 冻结校准(sha `28750276…`);零曲率/零增益 `K≡1`。
目标核权 min 0.4624 / q50 1.0 / max 2.2723 / mean 1.0285,enhanced=damped=0.5。

## 3. Stage2 结果

- 4 卡 DDP,per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42、KMeans random_state 42;
  训练 47.76 s,smoke collision 0.0842 → 正式 final collision 0.038198。
- SID:`l1_hard_er 17.7104`;collision `0.975811/0.345394/0.038097`;占用 `240/255/256`;
  P `0.111012`、N `0.006268`;conditional enrichment `2.5208` bits;L3 refinement gain `0.8308` bits。
- 准入:`allow=true`,quant `0.108664`,effective rank `9.1305`(warnings only)。
- 持久化记录:`results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq/stage2_metrics/896ee096…#.json`。

## 4. Stage3 结果

| 指标 | 值 |
|---|---|
| n_eval / beam / epochs | 24,772 / 20 / 150 |
| hits@10 | **2,402**(R@10 `0.096964`) |
| hits@5 | 1,920(R@5 `0.077507`) |
| nDCG@10 / @5 | `0.071648` / `0.065413` |
| 首失 L1 / L2 / L3 / full | 12,512 / 7,904 / 1,195 / 759 |
| 条件 L2\|L1 / L3\|L2 | `0.355302` / `0.725666` |
| 零命中 L1 / L2 / L3 / full | `0.505086` / `0.824156` / `0.872396` / `0.903036` |
| rank_mismatches | 0 |

## 5. 对照(同 24,772 行)

| arm | hits | R@10 | Δ vs v29 | gained/lost | L1首失 | L2首失 | L3首失 | full首失 | L2\|L1 | L3\|L2 | er |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v29 #903 | 2,402 | 0.0970 | 0 | — | 12,512 | 7,904 | 1,195 | 759 | 0.3553 | 0.7257 | 17.710 |
| v28 #901 | 2,573 | 0.1039 | -171 | 344/515 | 11,795 | 8,270 | 1,333 | 801 | 0.3627 | 0.7168 | 20.561 |
| v27 #898 | 2,537 | 0.1024 | -135 | 355/490 | 12,038 | 8,056 | 1,341 | 800 | 0.3674 | 0.7133 | 20.336 |
| v22 #836 | 2,497 | 0.1008 | -95 | 402/497 | 12,474 | 7,727 | 1,268 | 806 | 0.3717 | 0.7226 | — |
| baseline #501 | 2,451 | 0.0989 | -49 | 399/448 | 12,807 | 7,965 | 887 | 662 | 0.3343 | 0.7782 | — |
| expert #604 | 2,611 | 0.1054 | -209 | 342/551 | 12,202 | 7,903 | 1,297 | 759 | 0.3713 | 0.7221 | — |
| expert #579 | 2,610 | 0.1054 | -208 | 359/567 | 12,254 | 7,808 | 1,386 | 714 | 0.3763 | 0.7057 | — |
| base_rq | 2,093 | 0.0845 | +309 | 892/583 | 13,845 | 7,484 | 718 | 632 | 0.3151 | 0.7915 | — |
| R2 163 | 2,550 | 0.1029 | -148 | 382/530 | 12,318 | 8,108 | 1,038 | 758 | 0.3490 | 0.7612 | — |
| R2 123 | 2,566 | 0.1036 | -164 | 607/771 | 12,117 | 8,353 | 995 | 741 | 0.3399 | 0.7687 | — |

## 6. 协议与锁

- Stage3 协议:`NUM_EPOCHS=150`、`NO_EVAL=True`、`SKIP_TEST=False`、`SEED=42`、`BEAM_SIZE=20`;
  `batch_size 1024/process`、global 4096、world 4;同轮 in-test trace,未 replay。
- 锁定文件零 diff;`target_identity.json` 为侧车(与 Stage4 target 校验同源,sha `e01c8b9b…`)。
- 无消融、无调参、无第二 seed;单次正式运行。

## 7. 判定

`FAIL`:2,402 < 2,451 门槛,且低于 v27/v28。v28(`2,573`)仍为该系列最好;

## 8. 证据

`results/research/issue903/`(CONTRACT/RUN_LOG/DIAGNOSIS 前置证据、TARGET_AUDIT、STAGE2_METRICS、
SID_ADMISSION、STAGE3_ANALYSIS、STAGE4_COMPARE、各命令日志);R2 `r2:genrec/441/`。
