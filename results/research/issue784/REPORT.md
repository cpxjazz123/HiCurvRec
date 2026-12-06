# Issue #784 report — graphwedge K_geo v10 full run (Stage2/3/4)

Generation: `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v10_rq/logs/Amazon_2018_Instruments/Dec-07-2026_10-31-26`
Stage2 run: `stage2_f19e67d73dc544268e5c8d21bd1ccecc` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
SID sha256: `488b4ece0d0c1263f5b8a2a338d2ee7769f35d3acc1d07d1a7d702f2bec902c1`
Stage3 checkpoint sha256: `8631206dc8c6bca8717d195c3df521e6795340a553d6f203e229cdfa611fb66c`
Archive binding sha256: `60b984e1d7fd46c284b5b3a0d0acbede40734ab0a356c1766f95941a89b2be18`

## Headline

`test_final.json` and the independent four-shard reduction
(`tools/iteration/analysis.py::reduce_predictions`) give identical numbers.

| metric | value |
|---|---:|
| hits@10 | **2,428 / 24,772** |
| Recall@10 | **0.09801388664621347** |
| Recall@5 | 0.07843533021152914 |
| NDCG@10 | 0.07278164453675452 |
| frozen gate (#501 Euclidean baseline) | 2,451 (`0.09894235427095108`) |
| verdict | **FAIL (−23 hits, −0.093 pp)** |

Protocol: 4-rank DDP, per-rank 1,024, global 4,096, 150 epochs, seed 42, beam 20, same-run
step-by-step trace; `rank_mismatches=0`; Stage4 `PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261206T234204Z.json`).

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | Δ pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| `#501` baseline_ref | 2,451 | **−23** | −0.0928 | 472 | 495 |
| v5 `#751` | 2,541 | −113 | −0.4562 | 405 | 518 |
| v9 `#778` | 2,415 | **+13** | +0.0525 | 441 | 428 |
| v1 `#741` | 2,478 | −50 | −0.2018 | 430 | 480 |
| `#739` unified | 2,459 | −31 | −0.1251 | 433 | 464 |
| expert `#604` | 2,611 | −183 | −0.7387 | 362 | 545 |
| expert `#579` | 2,610 | −182 | −0.7347 | 361 | 543 |
| `#647` | 2,578 | −150 | −0.6055 | 390 | 540 |
| base_rq | 2,093 | +335 | +1.3523 | 917 | 582 |
| R2 163 graphcoord | 2,550 | −122 | −0.4925 | 391 | 513 |
| R2 123 beh | 2,566 | −138 | −0.5571 | 632 | 770 |

## Layer diagnostics (from `decode_trace.npz`)

| item | v10 | #501 baseline | v9 #778 | v5 #751 |
|---|---:|---:|---:|---:|
| first loss L1 / L2 / L3 / full | 12,548 / 7,753 / 1,278 / 765 | 12,807 / 7,965 / 887 / 662 | 12,638 / 7,896 / 1,033 / 790 | 12,070 / 7,967 / 1,332 / 862 |
| conditional L2 given L1 | **0.3658** | 0.3343 | 0.3493 | 0.3728 |
| conditional L3 given L2 | **0.7142** | 0.7782 | 0.7563 | 0.7187 |
| zero-hit L1 / L2 / L3 / full | 0.5065 / 0.8195 / 0.8711 / 0.9020 | 0.5170 / 0.8385 / 0.8743 / 0.9011 | 0.5102 / 0.8289 / 0.8706 / 0.9025 | 0.4872 / 0.8089 / 0.8626 / 0.8974 |
| `l1_hard_er` | 18.8890 | — | 15.8581 | — |
| SID L3 collision | 0.03729 | — | 0.03185 | — |

v10 restores the v5-style L1→L2 survival (0.3658 vs v9 0.3493, v5 0.3728) and gains +13 hits
over v9, but it **loses** at L2→L3 (0.7142 vs v9 0.7563) with 1,278 L3 first-losses versus
1,033, which is where the net −23 against the Euclidean baseline comes from.

## Kernel and Stage2 audit

- Kernel recomputed from the frozen #572 calibration: `[0.205776, 1.128355]`, q25/q50/q75
  `0.5168 / 0.8769 / 0.9911`, mean `0.753297`, enhanced `22.08%` / damped `77.92%`;
  max abs drift versus the #780 identity `0.0`.
- SID: L1/L2/L3 collision `0.975408 / 0.348115 / 0.037291`, occupancy `244/256/256`,
  `l1_hard_er 18.889044`, L1 P/N `0.107944 / 0.005715`, enrichment `2.899307` bits,
  `l3_refinement_gain_bits 0.854117`.
- Admission gate (`sid_quality`): `collision 0.0373 < 0.40` → `allow=true`; quant error `0.127`
  and effective rank `11.42` are outside the diagnostic band (warnings only, per §89).
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500` to weight `0.02`; at epoch 975
  `graph_loss=0.00454`, `graph_valid_rows=824.3`, coverage `0.9991`.

## Knowledge increment

- v5 → v10 field correlation is Pearson `0.9878` / Spearman `0.9925` (v9 ↔ v5 was `0.0016` /
  `0.0488`), so v10 reproduces the v5 damping field much more closely than v9 did, yet it still
  trails v5 by 113 hits. Restoring the joint scale plus the asymmetric range explains only part
  of v5's +126 advantage over v9: v10 recovers 13 of those 126 hits.
- The residual 113-hit gap cannot be decomposed into kernel-tail shape versus run noise inside
  this issue: the tails still differ (65.9% of edges by >10%, 14.8% sign disagreement, Procrustes
  residual `0.385`), and §19g forbids a second seed.
- The mechanism's own layer signature flipped: v10 beats v9 on L2|L1 but is worse on L3|L2. The
  next hypothesis must target the L2→L3 transition rather than the far-edge damping, which this
  run shows is no longer the dominant deficit.
