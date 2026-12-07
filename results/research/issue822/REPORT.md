# Issue #822 report — graphffl K_geo v18 full Stage2/3/4

Authorized full run of the locked v18 FFL candidate (`5c49b1aa7d`); no tuning, no multi-seed.

## Result

| metric | value |
|---|---:|
| hits@10 | **2,306 / 24,772** |
| Recall@10 | **0.09308897** |
| Recall@5 | 0.07476183 |
| NDCG@10 | 0.06982605 |
| NDCG@5 | 0.06396045 |
| Δ vs #700 mean 2,279.00 | **+27 (PASS)** |
| Δ vs #700 R1/R2/R3 (2,307/2,206/2,324) | −1 / +100 / −18 |
| Δ vs #683 stage1 2,321 | −15 |
| Δ vs #774 v9 2,437 | −131 |
| Δ vs base_rq 2,093 | +213 |
| Δ vs R2 163 2,550 / R2 123 2,566 | −244 / −260 |
| first-loss L1/L2/L3/full | 13,457 / 7,799 / 559 / 651 |
| conditional L2\|L1 / L3\|L2 | 0.31074 / 0.84101 |
| rank mismatches | **0** |

The frozen gate passes by +27, but the candidate sits inside the #700 baseline's own
118-hit rerun span and 131 below the v9 mechanism. This is a valid neutral result:
the v18 kernel did not improve the FFL arm.

## Pipeline

- Stage2 `stage2_c4e58baa48ca4667ad2296d2e07b5380`: 4×L40S, world 4, per-rank 1024, global 4096,
  1000/1000 epochs, exit 0; SID `be314234…`, L3 collision `0.023181`, `l1_hard_er 14.006158`,
  kernel drift `0.0`, 71,310 directed edges.
- Stage3 `Dec-07-2026_20-40-09`: 4-card DDP, 150/150 epochs, seed 42, beam 20, in-test trace,
  `rank_mismatches=0`; checkpoint `fe765977…`, binding `0d5d6bb6…`.
- Stage4 audit `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T094906Z`).
- R2 `r2:genrec/422/` (51 files, ledger updated).

## Independent recompute

`replay_reduction.py` (reuses `tools/iteration/analysis.py` + `identity.py`) reproduces
`hits10 = 2306` and all four metrics within `1e-10`; the SID-chain cross-check against the
§63 record is `PASS`.

## Five-motif summary

| motif | mechanism | hits |
|---|---|---:|
| graphwedge | v11 | 2,569 |
| graphm4 | v11 | 2,340 |
| graphm3 | v13 | 2,344 |
| graphrecip | v18 | 2,313 |
| **graphffl** | **v18** | **2,306** |

The graphffl arm is the only motif where v18 does not exceed its prior best (#774 v9 2,437).
Its mechanism signature is a strong L3 chain (L3 first-loss 559, `L3|L2 0.8410`) but the
weakest L2 conditioning (`L2|L1 0.3107`), and the widened kernel tail did not convert into
recall at 10.
