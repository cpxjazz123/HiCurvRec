# Issue #901 VERDICT — K_geo v28 第二段全链实跑

## 判定

**PASS（全链验收通过）。** 锁定 SHA `7e5d0decac`；五个机制文件与 `model/*.py` 零改动；单次正式
Stage2（1000 epochs）+ Stage3（150 epochs）；Stage4 `PASS`、`archive_ready=true`、`issues=[]`；
R2 `r2:genrec/440/` 六件套齐全。`test_R@10 = 0.103867`（**2,573 / 24,772**），高于 0.065 门槛、
#501（2,451）、v22（2,497）、v27（2,537）、R2 163（2,550）、R2 123（2,566），仍低于
#604（2,611）与 #579（2,610）。

## 验收对账

| 编号 | 结论 | 证据 |
|---|---|---|
| C1 | PASS：v28 coords `c5554e3c… / 0cfb39ae…`，valid 9913；核权 min 0.4183 / q50 1.0000 / max 1.7062 / mean 0.9510 / enhanced 50% / damped 50%；identity 与重算零漂移 | `TARGET_AUDIT.json`、`results/research/issue900/graphwedge_geokernel_v28_identity.json` |
| C2 | PASS：Stage2 `stage2_fb57b8ab69d54f9ba8868dd12d80a7ff`，world 4、per-rank 1024、global 4096、1000 epochs、seed 42；SID SHA `844b2b3a…`；三层碰撞 0.9752/0.3581/0.036686；占用 246/254/256；`l1_hard_er=20.5609`；P/N 见下 | `STAGE2_METRICS.json` |
| C3 | PASS：既有闸门 `allow=true`，collision 0.036686 < 0.40；quant_error 0.1253、effective_rank 10.868（告警，不阻断） | `SID_ADMISSION.json` |
| C4 | PASS：Stage3 4 卡 DDP、per-rank 1024/global 4096、150 epochs、seed 42、beam 20、同轮 final test；checkpoint `68a1eb21…`；decode trace `rank_mismatches=0`；predictions/trace/table/manifest/meta 齐全 | `TEST_FINAL.json`、`STAGE3_ANALYSIS.json` |
| C5 | PASS：Stage4 `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 `r2:genrec/440/` 52 文件，六项齐全 | `STAGE4_AUDIT.json`、`R2_UPLOAD.log`、`r2_ledger.json` |
| C6 | PASS：24,772 行对照报告（见下），配对差/行级互换、首失、条件、`er`、逐层零命中齐全 | `STAGE3_ANALYSIS.json` |
| C7 | PASS：核心机制文件与 model 零 diff（仅新增 `target_identity.json` provenance sidecar）；无 replay；协议 receipt 一致 | `RUN_LOG.md`、`RESULTS.json` |

## Stage3 结果（24,772 行，同轮 in-test trace）

- hits@10 = **2,573**；Recall@10 = **0.103867**；Recall@5 = 0.081826；NDCG@10 = 0.076143。
- 首失：L1 11,795 / L2 8,270 / L3 1,333 / full-SID 801。
- 条件：L2|L1 = 0.362719；L3|L2 = 0.716805。
- 逐层零命中：L1 0.476142 / L2 0.809987 / L3 0.863798 / full 0.896133。
- `er`（Stage2 `l1_hard_er`）= 20.5609；l3_collision = 0.036686；l3_refinement_gain = 0.88018 bits。

## 对照与配对

| 参照 | hits | Δhits | 配对 gained / lost |
|---|---:|---:|---:|
| #501 baseline_ref | 2,451 | **+122** | 543 / 421 |
| v22 #836 | 2,497 | **+76** | 465 / 389 |
| v27 #898 | 2,537 | **+36** | 438 / 402 |
| #604 orthogeospec | 2,611 | −38 | 409 / 447 |
| #579 riccisigned_v3 | 2,610 | −37 | 431 / 468 |
| base_rq | 2,093 | +480 | 1,018 / 538 |
| R2 163 graphcoord | 2,550 | +23 | 463 / 440 |
| R2 123 beh | 2,566 | **+7** | 687 / 680 |

所有参照的 in-test trace hits 与记录值逐一相等；配对按 `global_row` 对齐（24,772 行全等）。

## 结论

v28 的非负曲率模长加权相对 v27 再 +36 hits（+122 vs #501、+76 vs v22），并首次超过 R2 123/163；
但仍低于 #604/#579 38/37 hits。门槛（test_R@10 > 0.065）通过，方向有效但尚未达到最强参照。
