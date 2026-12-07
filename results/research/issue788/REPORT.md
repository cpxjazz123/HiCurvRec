# Issue #788 report — graphm4 K_geo v11 full run (Stage2/3/4)

Generation: `results/stage3_T5Train/TIGER_2018_graphm4_geokernel_v11_rq/logs/Amazon_2018_Instruments/Dec-07-2026_12-03-58`
Stage2 run: `stage2_252a87b8df114ef6b9656f274c87b49c` (exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs)
SID sha256: `eb334168e66b37e858757751627a230624e1260222591d28959a88f8b8002e9d`
Stage3 checkpoint sha256: `3f9b321d8d720c88442a17c1c04389c8e2958bb8c833bdc87995aff66b4b280c`
Archive binding sha256: `89650e3906da209e10b77d19ebf3e369dc6ef76712dca23b5eb2ce66cf2d4aaa`

## Headline

`test_final.json` and the independent four-shard reduction are identical.

| metric | value |
|---|---:|
| hits@10 | **2,340 / 24,772** |
| Recall@10 | **0.09446148877765219** |
| Recall@5 | 0.07581139996770547 |
| NDCG@10 | 0.07056500560942103 |
| frozen gate (#495 graphm4 baseline) | 2,306 |
| verdict | **PASS (+34 hits, +0.137 pp)** |

Protocol: 4-rank DDP, per-rank 1,024, global 4,096, 150 epochs, seed 42, beam 20, same-run
step-by-step trace; `rank_mismatches=0`; Stage4 `PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T011316Z.json`).

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | gained | lost |
|---|---:|---:|---:|---:|
| `baseline_ref_495` | 2,306 | **+34** | 414 | 380 |
| `stage1_663` (overlapdamp v2) | 2,404 | −64 | 360 | 424 |
| `v5_754` | 2,368 | −28 | 415 | 443 |
| `ref_740` (unified) | 2,364 | −24 | 409 | 433 |
| `curvdiff` | 2,313 | +27 | 466 | 439 |
| `base_rq` | 2,093 | +247 | 888 | 641 |
| R2 163 graphcoord | 2,550 | −210 | 399 | 609 |
| R2 123 beh | 2,566 | −226 | 620 | 846 |

## Layer diagnostics (from `decode_trace.npz`)

| item | v11 m4 | #495 baseline | #663 stage1 | v5 #754 | #740 |
|---|---:|---:|---:|---:|---:|
| first loss L1 / L2 / L3 / full | 11,967 / 8,596 / 1,116 / 753 | 11,932 / 8,461 / 1,288 / 785 | 11,858 / 8,575 / 1,176 / 759 | 11,936 / 8,534 / 1,221 / 713 | 12,523 / 8,002 / 1,200 / 683 |
| conditional L2 given L1 | 0.3287 | 0.3410 | 0.3360 | 0.3352 | 0.3467 |
| conditional L3 given L2 | 0.7349 | 0.7059 | 0.7290 | 0.7162 | 0.7174 |
| zero-hit L1 / L2 / L3 / full | 0.4831 / 0.8301 / 0.8751 / 0.9055 | — | — | — | — |
| `l1_hard_er` | 11.8117 | — | — | — | — |
| SID L3 collision | 0.035376 | — | — | — | — |

The m4 field buys its gain at L3 (1,116 first-losses vs the baseline 1,288; `L3|L2 0.7349` vs
0.7059) while `L2|L1` is slightly below the baseline (0.3287 vs 0.3410). It is the strongest m4
arm on the L3 side among those measured here, and its remaining `64`-hit gap to stage-1 `#663`
lives at the earlier layers.

## Kernel and Stage2 audit

- Kernel recomputed from the frozen #553 calibration: `[0.768711, 1.052848]`,
  q25/q50/q75 `0.9164 / 0.9380 / 0.9723`, mean `0.946326`, enhanced `13.16%` / damped `86.84%`;
  max abs drift versus the #787 identity `0.0`.
- SID: L1/L2/L3 collision `0.974904 / 0.346100 / 0.035376`, occupancy `249/256/256`,
  `l1_hard_er 11.811661`, L1 P/N `0.073753 / 0.006244`, enrichment `2.034301` bits,
  `l3_refinement_gain_bits 0.843271`.
- Admission gate: `allow=true`, collision `0.0354 < 0.40`; quant error `0.086` and effective rank
  `7.92` inside the diagnostic band, **no warnings**.
- Graph coordinate loss engaged from `RAMP_START_EPOCH=500` to weight `0.02`.

## Knowledge increment

- The v11 mechanism transfers to a second motif: it clears the m4 gate by `+34` over the #495
  baseline (`+27` over the calibrated-curvature arm) and is within 24–64 hits of the three m4
  experts, without any refit or tuning.
- The m4 gain is four times smaller than the wedge gain, so the field is milder
  (`mean 0.946` vs `0.671`) and the effect appears at the L3 code rather than at L1 — the opposite
  layer signature of the wedge arm, consistent with each motif's own calibration.
- The `enhanced_share 13.16%` m4 field is above the wedge's 5.65%; the mechanism's constants are
  shared, so the difference is entirely in the calibration (gain and block scales).
