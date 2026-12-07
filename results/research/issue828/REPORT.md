# Issue #828 report — graphm4 K_geo v20 full Stage2/3/4

Authorized run of the locked v20 m4 candidate (`94caa70ce9`); no tuning, no multi-seed.

## Result

| metric | value |
|---|---:|
| hits@10 | **2,372 / 24,772** |
| Recall@10 | **0.09575327** |
| Recall@5 | 0.07770870 |
| NDCG@10 | 0.07229425 |
| NDCG@5 | 0.06649509 |
| Δ vs #495 baseline 2,306 | **+66 (PASS)** |
| Δ vs #663 2,404 | −32 |
| Δ vs v5 2,368 | +4 |
| Δ vs v11 2,340 | +32 |
| Δ vs #553 2,313 | +59 |
| Δ vs base_rq 2,093 | +279 |
| Δ vs R2 163 / R2 123 | −178 / −194 |
| first-loss L1/L2/L3/full | 12,419 / 7,964 / 1,308 / 709 |
| conditional L2\|L1 / L3\|L2 | 0.35530 / 0.70198 |
| rank mismatches | **0** |

`v20(m4) > 2,306` ⇒ **five-motif compatibility achieved** (wedge, m4, m3, recip, ffl all
implemented, run and above their frozen baselines).

## Pipeline

- Stage2 `stage2_0ea980d6231c447cbe76278d82c7367e`: 4×L40S, world 4, per-rank 1024,
  global 4096, 1000/1000 epochs, exit 0; SID `4982fe4a…`, L3 collision `0.036384`,
  `l1_hard_er 13.051929`, kernel drift `0.0`, 786,506 motif edges.
- Stage3 `Dec-07-2026_22-24-51`: 4-card DDP, 150/150 epochs, seed 42, beam 20, in-test
  trace, `rank_mismatches=0`; checkpoint `a40d50a1…`, binding `d8c4fa68…`.
- Stage4 audit `PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T113332Z`).
- R2 `r2:genrec/425/` (53 files, ledger updated).

## Independent recompute

`replay_reduction.py` reproduces `hits10 = 2372` and all four metrics within `1e-10`;
the SID-chain cross-check against the §63 record is `PASS`.

## Five-motif summary

| motif | mechanism | hits |
|---|---|---:|
| graphwedge | v11 | 2,569 |
| graphm4 | **v20** | **2,372** |
| graphm3 | v13 | 2,344 |
| graphrecip | v18 | 2,313 |
| graphffl | v18 | 2,306 |

The v20 score transition is a positive, modest gain on graphm4 (+66 over baseline, +32
over v11, +4 over v5) and completes the five-motif v20 run set; it remains 32 below #663.
