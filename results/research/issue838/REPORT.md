# Issue #838 REPORT — graphm3 K_geo v22

## 1. Stage2

| field | value |
|---|---|
| run_id | `stage2_db182edcbaf04b9c8501e2b0afa55601` |
| protocol | world 4, per-rank 1024, accum 1, global 4096, 1000/1000, seed 42 |
| SID | `5a8bfd798e871dde3fe73453f8ce2847bd9706bd03010f18fbc3b9d872af491f` |
| collisions L1/L2/L3 | `0.975811 / 0.438218 / 0.077706` |
| occupancy | `[240, 255, 256]` |
| l1_hard_er | `13.5795` |
| P / N / C | `0.096884 / 0.007135 / 2.30744` |
| kernel drift | **0.0** |
| C3 gate | allow=true, **no warnings** (quant 0.0593, rank 4.215) |

## 2. Stage3

| field | value |
|---|---|
| generation | `Dec-08-2026_00-38-24` |
| checkpoint sha | `c850988f9714f82e8c3081fdb7315ec19c018746792d6e8a8b4ca15b41c96437` |
| hits@10 / R@10 | **2,254 / 0.090990** |
| R@5 / NDCG@10 / NDCG@5 | `0.073107 / 0.067460 / 0.061697` |
| first loss L1/L2/L3/full | `12,092 / 8,270 / 1,177 / 979` |
| L2\|L1 / L3\|L2 | `0.347792 / 0.733107` |
| rank mismatches | `0` |
| archive_binding sha | `35a98f929b609dcce18af1bb1ca0c214538b4e068bd177eb8c1b92aa8a30484f` |

## 3. Paired comparison (24,772 rows)

| reference | hits | Δ | win/loss |
|---|---:|---:|---:|
| #653 seed a | 2,367 | −113 | 333/446 |
| #653 seed b | 2,237 | **+17** | 394/377 |
| #653 seed c | 2,300 | −46 | 354/400 |
| v13 #797 | 2,344 | **−90** | 335/425 |
| v7 #763 | 2,377 | −123 | 367/490 |
| #579 | 2,366 | −112 | 348/460 |
| base_rq | 2,093 | +161 | 819/658 |
| R2 163 | 2,550 | −296 | 352/648 |
| R2 123 | 2,566 | −312 | 556/868 |

## 4. Stage4 / replay / R2

- Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
- Replay `reduction_match=true`, `sid_chain=PASS`.
- R2: **`r2:genrec/429/`**, 52 files (six-piece set verified).

## 5. Verdict

**FAIL vs the m3 baseline** (2,254 < 2,301.33; −47.33). L1 is the family's best (12,092 first-losses)
but L2 degrades to 8,270, which dominates the net loss; v22 does not transfer the wedge gain to m3.
No reruns/tuning per §19g.
