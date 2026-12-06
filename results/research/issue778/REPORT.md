# Issue #778 report — graphwedge K_geo v9 full run (Stage2/3/4)

Generation: `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v9_rq/logs/Amazon_2018_Instruments/Dec-07-2026_01-15-41`
Stage2 run: `stage2_f6418e1794514f418b4d2eb5c2ba04a0` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
SID sha256: `0a45851ea22db7ede366b9eaa198212422d9e2176388ae2aa0c4398de7c87992`
Stage3 checkpoint sha256: `4d5e2108abe49c312066e542ee1c78f7944e15cc814e2172f3ae87a96c775964`

## Headline

Recomputed three ways and identical: `test_final.json`, independent four-shard reduction
(`tools/iteration/analysis.py::reduce_predictions`), and the `decode_trace.npz` hit column.

| metric | value |
|---|---:|
| hits@10 | **2,415 / 24,772** |
| Recall@10 | **0.09748910059744874** |
| Recall@5 | 0.07859680284191829 |
| NDCG@10 | 0.07265143180814923 |
| frozen gate (#501 Euclidean baseline) | 2,451 (`0.09894235427095108`) |
| verdict | **FAIL (−36 hits, −1.47%)** |

Protocol: 4-rank DDP, per-rank 1,024, global 4,096, 150 epochs, seed 42, beam 20, same-run
step-by-step trace; `rank_mismatches=0`; `archive_binding_sha256 c232b2a2…`.

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | Δ pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| `#501` baseline_ref | 2,451 | −36 | −0.1453 | 429 | 465 |
| v5 `#751` | 2,541 | −126 | −0.5086 | 408 | 534 |
| v1 `#741` | 2,478 | −63 | −0.2543 | 413 | 476 |
| `#739` unified | 2,459 | −44 | −0.1776 | 403 | 447 |
| expert `#604` | 2,611 | −196 | −0.7912 | 355 | 551 |
| expert `#579` | 2,610 | −195 | −0.7872 | 376 | 571 |
| `#647` | 2,578 | −163 | −0.6580 | 394 | 557 |
| base_rq | 2,093 | +322 | +1.2999 | 916 | 594 |
| R2 163 graphcoord | 2,550 | −135 | −0.5450 | 409 | 544 |
| R2 123 beh | 2,566 | −151 | −0.6096 | 634 | 785 |

## Layer diagnostics (from `decode_trace.npz`)

| item | candidate | #501 baseline | v5 #751 |
|---|---:|---:|---:|
| first loss L1 / L2 / L3 / full | 12,638 / 7,896 / 1,033 / 790 | 12,807 / 7,965 / 887 / 662 | 12,070 / 7,967 / 1,332 / 862 |
| conditional L2 given L1 | 0.3493 | 0.3343 | 0.3728 |
| conditional L3 given L2 | 0.7563 | 0.7783 | 0.7187 |
| zero-hit L1 / L2 / L3 / full | 0.5102 / 0.8289 / 0.8706 / 0.9025 | 0.5170 / 0.8385 / 0.8743 / 0.9011 | 0.4872 / 0.8089 / 0.8626 / 0.8974 |
| `l1_hard_er` | 15.8581 | — | — |
| SID L3 collision | 0.03185 | — | — |

The analytic v9 kernel improves L1 survival over the #501 baseline (12,638 vs 12,807 first-loss)
and keeps a higher `L3|L2` than v5 (0.756 vs 0.719), but loses rows at the L3/full-SID stage
(1,033/790 vs 887/662) and has a lower `L2|L1` than v5 (0.349 vs 0.373), netting −126 vs v5.

## Kernel and Stage2 audit

- Kernel `[0.6674494, 1.4158657]`, mean `0.9838327`, enhanced `42.5973%` / damped `57.4027%`;
  recomputed from the frozen #572 calibration with **max abs drift 0.0** vs the #777 identity.
- SID: L1/L2/L3 collision `0.974703 / 0.322213 / 0.031848`, occupancy `251/256/256`,
  `l1_hard_er 15.858088449473522`, L1 P/N `0.093573 / 0.005901`, enrichment `2.656833` bits.
- SID gate `allow=true`, collision `0.03185 < 0.40`; quant_error `0.1089` and effective_rank
  `8.72` are warning-only diagnostics under CLAUDE.md §89.

## Next-step decision

The gate is **not met**, so the planned `graphm4` v9 transition is not justified by this
result. Under CLAUDE.md §19g this single run is final: no tuning, no second seed, no ablation.
Any further wedge work is a new mechanism design, not a rerun; the measured fingerprint for
that design is the layer asymmetry above (better L1 survival and `L3|L2`, worse `L2|L1` and
L3/full conversion), plus the fact that v5's 257-knot map still leads v9 by 126 hits.

## Archive and audit

- Stage4: `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/stage4/audits/audit_20261206T142501Z.json`).
- R2: `r2:genrec/404/`, ledger entry `404` with 52 file checksums and 24 recall keys
  (`results/research/issue139/r2_ledger.json`); upload log `R2_UPLOAD.log`.
