# Issue #898 VERDICT — K_geo v27 第二段全链实跑

## 判定

**PASS（全链验收通过）。** 锁定 SHA `c564e27248`；`model/*.py` 与五个机制文件零改动；单次正式
Stage2（1000 epochs）+ Stage3（150 epochs）；Stage4 `PASS`、`archive_ready=true`、`issues=[]`；
R2 `r2:genrec/438/` 六件套齐全。`test_R@10 = 0.102414`（**2,537 / 24,772**），高于 0.065 门槛与
v22（2,497）、#501 baseline（2,451），低于 #604（2,611）、#579（2,610）、R2 123（2,566）、
R2 163（2,550）。

## 验收对账

| 编号 | 结论 | 证据 |
|---|---|---|
| C1 | PASS：v27 coords `50f7af60… / 982aabc0…`，valid 9913；核权 min 0.4164 / q50 1.0000 / max 1.6587 / mean 0.9549 / enhanced 50% / damped 50%；identity 与重算零漂移 | `TARGET_AUDIT.json`、`results/research/issue897/graphwedge_geokernel_v27_identity.json` |
| C2 | PASS：Stage2 `stage2_8edb83a8f09d46609a5b2c0009481ccd`，world 4、per-rank 1024、global 4096、1000 epochs、seed 42；SID SHA `8e2bd201…`；三层碰撞 0.9759/0.3635/0.03991；占用 239/256/256；`l1_hard_er=20.3362`；P/N 见下 | `STAGE2_METRICS.json`、`STAGE2_METRICS.log` |
| C3 | PASS：既有闸门 `allow=true`，collision 0.03991 < 0.40；quant_error 0.122、effective_rank 10.877（告警，不阻断） | `SID_ADMISSION.json` |
| C4 | PASS：Stage3 4 卡 DDP、per-rank 1024/global 4096、150 epochs、seed 42、beam 20、同轮 final test；checkpoint `97de0c22…`；decode trace `rank_mismatches=0`；predictions/trace/table/manifest/meta 齐全 | `TEST_FINAL.json`、`STAGE3_ANALYSIS.json` |
| C5 | PASS：Stage4 `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 `r2:genrec/438/` 51 文件，stage2_source/item_sids/rqvae_best/recall/decode_trace/decode_trace_table 六项齐全 | `STAGE4_AUDIT.json`、`R2_UPLOAD.log`、`r2_ledger.json` |
| C6 | PASS：24,772 行对照报告（见下），配对差/行级互换、首失、条件、`er`、逐层零命中齐全 | `STAGE3_ANALYSIS.json` |
| C7 | PASS：核心机制文件与 model 零 diff（仅新增 `target_identity.json`  provenance sidecar）；无 replay；Stage2/3 协议 receipt 一致 | `RUN_LOG.md`、`RESULTS.json` |

## Stage3 结果（24,772 行，同轮 in-test trace）

- hits@10 = **2,537**；Recall@10 = **0.102414**；Recall@5 = 0.081019；NDCG@10 = 0.075896。
- 首失：L1 12,038 / L2 8,056 / L3 1,341 / full-SID 800。
- 条件：L2|L1 = 0.367363；L3|L2 = 0.713339。
- 逐层零命中：L1 0.485952 / L2 0.811158 / L3 0.865291 / full 0.897586。
- `er`（Stage2 `l1_hard_er`）= 20.3362；l3_collision = 0.03991；l3_refinement_gain = 0.87785 bits。

## 对照与配对

| 参照 | hits | Δhits | 配对 gained / lost |
|---|---:|---:|---:|
| #501 baseline_ref | 2,451 | **+86** | 513 / 427 |
| v22 #836 (R2 428) | 2,497 | **+40** | 453 / 413 |
| #604 orthogeospec | 2,611 | −74 | 419 / 493 |
| #579 riccisigned_v3 | 2,610 | −73 | 421 / 494 |
| base_rq | 2,093 | +444 | 988 / 544 |
| R2 163 graphcoord | 2,550 | −13 | 447 / 460 |
| R2 123 beh | 2,566 | −29 | 673 / 702 |

所有参照的 in-test trace hits 与其记录值逐一相等；配对按 `global_row` 对齐（24,772 行全等）。

## 结论

v27 修复了 v23 的截断问题（中位数中性、上限 1.659、下限 0.416），相对 #501 与 v22 分别 +86、+40；
但仍低于 #604/#579 与 R2 123/163。门槛（test_R@10 > 0.065）通过，机制方向有效但未超过最强参照。
