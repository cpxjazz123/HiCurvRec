# Issue #818 report — K_geo v18 (graphrecip) full Stage2/3/4

Part 2 (authorized run). Mechanism locked at `c6efe6e8d4`; no tuning, no multi-seed.

## Result

| metric | value |
|---|---:|
| hits@10 | **2,313 / 24,772** |
| Recall@10 | **0.09337155** |
| Recall@5 | 0.07447925 |
| NDCG@10 | 0.06865492 |
| NDCG@5 | 0.06258664 |
| Δ vs #719 mean 2,234.33 | **+78.67 (PASS)** |
| Δ vs v17 #812 2,120 | +193 |
| Δ vs v16 #809 2,234 | +79 |
| Δ vs v9 #772 2,266 | +47 |
| Δ vs #729 2,282 | +31 |
| Δ vs R2 163 2,550 / R2 123 2,566 | −237 / −253 |
| conditional L2\|L1 / L3\|L2 | 0.36840 / 0.68160 |
| first-loss L1/L2/L3/full | 12,530 / 7,732 / 1,436 / 761 |
| rank mismatches | **0** |

`test_R@10 > 0.065` → **PASS** (issue #25). The full paired table with row-level swaps is in
`VERDICT.md` / `STAGE3_ANALYSIS.json`.

## Pipeline

- Stage2 `stage2_2c13c84902024a6c83c6236c55fb1887`: 4×L40S, world 4, per-rank 1024, global 4096,
  1000/1000 epochs, exit 0; SID `fc7b215c…`, L3 collision `0.046664`, `l1_hard_er 18.528591`,
  kernel drift `0.0`.
- Stage3 `Dec-07-2026_19-47-49`: 4-card DDP, per-rank 1024, global 4096, 150/150 epochs,
  seed 42, beam 20, in-test trace, `rank_mismatches=0`; checkpoint sha `91079668…`.
- Stage4 audit: `PASS`, `archive_ready=true`, `issues=[]`.
- R2: `r2:genrec/421/`, 52 files, ledger updated.

## Independent recompute

`replay_reduction.py` (reuses `tools/iteration/analysis.py` + `identity.py`) reproduces
`hits10 = 2313` and all four metrics within `1e-10`, `reduction_match=true`; the SID-chain
cross-check against the §63 record is `PASS`.

## Meaning

The v18 target is the v9/v16 field with the v16 7.5% blend removed. It recovers the v17 loss and
beats every single-graphrecip K_geo variant, but still trails the two R2 graphcoord arms.
Stage2/3/4 are complete and archived; the issue is closed as a positive result.
