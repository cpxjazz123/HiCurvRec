# Issue #786 report — graphwedge K_geo v11 full run (Stage2/3/4)

Generation: `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v11_rq/logs/Amazon_2018_Instruments/Dec-07-2026_11-22-41`
Stage2 run: `stage2_95c70f95854047d499edf251395c0ad7` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
SID sha256: `09e79a2d85f907969798191d4ac116a7620b5e8111c81a66692cbfa750dff6cd`
Stage3 checkpoint sha256: `6ac43b8cafa2b0f9047eb76908cdc829ebb2a4db2f282057ab767b894c4db83c`
Archive binding sha256: `346b53d0a45851c74b427d0cf56a7621437d2e71ccb7fff9af8d83b5f7657ebd`

## Headline

`test_final.json` and the independent four-shard reduction are identical.

| metric | value |
|---|---:|
| hits@10 | **2,569 / 24,772** |
| Recall@10 | **0.10370579686743098** |
| Recall@5 | 0.08267398675924431 |
| NDCG@10 | 0.07628166616860532 |
| frozen gate (#501) | 2,451 (`0.09894235427095108`) |
| verdict | **PASS (+118 hits, +0.476 pp)** |

Protocol: 4-rank DDP, per-rank 1,024, global 4,096, 150 epochs, seed 42, beam 20, same-run
step-by-step trace; `rank_mismatches=0`; Stage4 `PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T003259Z.json`).

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | Δ pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| `#501` baseline_ref | 2,451 | **+118** | +0.4763 | 542 | 424 |
| v5 `#751` | 2,541 | **+28** | +0.1130 | 454 | 426 |
| v10 `#784` | 2,428 | **+141** | +0.5692 | 489 | 348 |
| v9 `#778` | 2,415 | +154 | +0.6217 | 530 | 376 |
| v1 `#741` | 2,478 | +91 | +0.3674 | 490 | 399 |
| `#739` unified | 2,459 | +110 | +0.4440 | 518 | 408 |
| expert `#604` | 2,611 | −42 | −0.1695 | 425 | 467 |
| expert `#579` | 2,610 | −41 | −0.1655 | 438 | 479 |
| `#647` | 2,578 | −9 | −0.0363 | 445 | 454 |
| base_rq | 2,093 | +476 | +1.9215 | 992 | 516 |
| R2 163 graphcoord | 2,550 | +19 | +0.0767 | 473 | 454 |
| R2 123 beh | 2,566 | +3 | +0.0121 | 686 | 683 |

## Layer diagnostics (from `decode_trace.npz`)

| item | v11 | #501 | v10 | v9 | v5 |
|---|---:|---:|---:|---:|---:|
| first loss L1 / L2 / L3 / full | 12,191 / 7,742 / 1,488 / 782 | 12,807 / 7,965 / 887 / 662 | 12,548 / 7,753 / 1,278 / 765 | 12,638 / 7,896 / 1,033 / 790 | 12,070 / 7,967 / 1,332 / 862 |
| conditional L2 given L1 | **0.3846** | 0.3343 | 0.3658 | 0.3493 | 0.3728 |
| conditional L3 given L2 | 0.6925 | 0.7782 | 0.7142 | 0.7563 | 0.7187 |
| zero-hit L1 / L2 / L3 / full | 0.4921 / 0.8047 / 0.8647 / 0.8963 | 0.5170 / 0.8385 / 0.8743 / 0.9011 | 0.5065 / 0.8195 / 0.8711 / 0.9020 | 0.5102 / 0.8289 / 0.8706 / 0.9025 | 0.4872 / 0.8089 / 0.8626 / 0.8974 |
| `l1_hard_er` | 18.7604 | — | 18.8890 | 15.8581 | 21.2770 |
| SID L3 collision | 0.038198 | — | 0.037291 | 0.031848 | — |

v11 has the best `L2|L1` of every wedge arm measured here (0.3846 vs v5 0.3728, `#579` 0.3763,
`#604` 0.3713) and a much lower L1 first-loss count than v10 (12,191 vs 12,548) — the affine
target restored exactly the L1/L2 fidelity #784 diagnosed as missing. Its weak side is `L3|L2`
(0.6925, below v10 0.7142 and v5 0.7187), which matches hypothesis H11 from #784: once the
target matches v5, the residual limit is the second→third code quantisation.

## Kernel and Stage2 audit

- Kernel recomputed from the frozen #572 calibration: `[0.160643, 1.167423]`,
  q25/q50/q75 `0.4603 / 0.7466 / 0.8951`, mean `0.671242`, enhanced `5.65%` / damped `94.35%`;
  max abs drift versus the #785 identity `0.0`.
- SID: L1/L2/L3 collision `0.975307 / 0.359303 / 0.038198`, occupancy `245/256/256`,
  `l1_hard_er 18.760354`, L1 P/N `0.112950 / 0.006021`, enrichment `1.639116` bits,
  `l3_refinement_gain_bits 0.891076`.
- Admission gate: `allow=true`, collision `0.0382 < 0.40`; quant error `0.128` and effective rank
  `11.65` outside the diagnostic band (warnings only, §89).
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500` to weight `0.02`.

## Knowledge increment

- H12 confirmed end to end: matching the v5 coordinates (Procrustes `0.0634` at the target)
  converts into recall — v11 gains `+141` over v10 and `+28` over the v5 lookup kernel, clearing
  the gate by `+118`.
- H11 sharpened: v11's `L2|L1` is now the best in the family while `L3|L2` is the worst; the
  remaining `41–42` hit gap to the expert arms (`#579`/`#604`) and `9` to `#647` sits in the
  L2→L3 step, not in far-edge damping.
- The `enhanced_share 5.65%` deviation flagged in #785 did not hurt: the target-fidelity criterion
  was the right one to trust.
