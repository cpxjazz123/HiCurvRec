# Issue #922 REPORT — K_geo v33 单卡完整 Stage2/3/4

## 身份

| 项 | 值 |
|---|---|
| Issue | #922(body sha `e730c8ec…`) |
| 锁定机制 SHA | `c1cb2bb74022`;累积 plumbing 提交 `f8686e1ffc` |
| Stage2 run | `stage2_8ae879d80df245cc8005b8c305da05e8` |
| Stage2 源码摘要 | `43324813…`;tree `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v33_rq` |
| Stage3 variant | `TIGER_2018_graphwedge_geokernel_v33_rq`,generation `Dec-08-2026_17-51-09` |
| 单卡口径 | `world_size=1`,micro-batch 1024,accum 4,global **4096**,seed 42 |

## Stage2(1000 epochs,单卡)

- 墙钟 1000 epochs `188.1 s`;日志配置 `accumulation_steps=4 global_batch=4096`。
- SID `2f38b01a601777116276ed5efb911ebe61eda78f99f88d98e06a2cbe3b535f56`;
  checkpoint sha `9a506b38…`。
- 碰撞 `0.974602 / 0.344689 / 0.037896`;占用 `252 / 256 / 256`;
  distinct triples `9,546`;`l1_hard_er=15.271167`。
- `entropy_bits` L1/L2/L3 = `7.582181 / 12.373233 / 13.187603`。
- P/N:`l1_positive_hit_rate=0.088043`,`l1_negative_hit_probability=0.005765`;
  `conditional_log_enrichment_bits=2.109153`;`l3_refinement_gain_bits=0.814369`。
- 核权 `1.149571 / 2.534526 / 6.282402 / 2.721824`(min/q50/max/mean),
  动态范围 `5.465×`;**`K<1` 占比 `0.000`**(本轮只检验增强型分支)。
- SID 准入 `allow=true`:collision `0.0379<0.4`,quant `0.0918`(band `0.035–0.100`),
  effective rank `8.15`(warning >8.0)。

## Stage3(150 epochs,单卡,beam 20)

| 指标 | 值 |
|---|---|
| `test_recall@10` / hits | **`0.0714516` / 1,770**(n=24,772) |
| `test_recall@5` | `0.0595430` |
| `test_ndcg@10` | `0.0552858` |
| `stage3_checkpoint_sha256` | `2ed0dede5036332d9e702e016614b932030e42588afa95923f6eadcae3da4d0d` |
| `archive_binding_sha256` | `d29088ecf89aafa85cc40d14d118d4d5a33065af18b7601c43c4686900d82bfe` |
| trace `rank_mismatches` | `0` |
| 首失 L1 / L2 / L3 / full-SID | `15,665 / 6,222 / 631 / 484` |
| 条件 `L2|L1` / `L3|L2` | `0.316789 / 0.781282` |
| 零命中占比 L1 / L2 / L3 / full | `0.632367 / 0.883538 / 0.909010 / 0.928548` |
| `er`(Stage2 `l1_hard_er`) | `15.271167` |

## 配对与对照(同 24,772 行)

| 参照 | 参照 hits | 差值 | gained / lost |
|---|---|---|---|
| baseline_ref `#501` | 2,451 | **−681**(−2.749 pp) | 426 / 1,107 |
| R2 163 `graphcoord` | 2,550 | −780(−3.149 pp) | 402 / 1,182 |
| R2 123 `beh` | 2,566 | −796(−3.213 pp) | 390 / 1,186 |
| `base_rq` | 2,093 | −323(−1.304 pp) | 500 / 823 |
| v28 `#901` | 2,573 | −803 | 无存量 trace,仅总数 |
| `#579` | 2,610 | −840 | 无存量 trace,仅总数 |
| `#604` | 2,611 | −841 | 无存量 trace,仅总数 |

## Stage4 / R2

- Stage4:`verdict=PASS`,`archive_ready=true`,`issues=[]`(`audit_20261208T071920Z.json`;首审因缺 `target_identity.json` 侧车 FAIL,补侧车后 PASS)。
- R2:六件套上传,`r2:genrec/446/`;54 个文件。

## 流程缺陷(如实记录)

`completion_receipt.json` 的 `world_size` 字段写作 `4`(框架取 `gpu_probe.required`),
而 trainer 权威记录是 `world_size=1, single_card=true, accum=4, global=4096`。
属报告字段缺陷;模型/SID/checkpoint/global batch/Stage3/Stage4 均不受影响。按 Issue
“不得重复运行”未重跑。见 `DEFECTS.json`。

## 判定

`hits=1,770 ≤ 2,573`,按 Issue 规则为**负结果/无提升**;回到第一段设计 v34。
本轮不锁定统一公式,不进入横向迁移。
