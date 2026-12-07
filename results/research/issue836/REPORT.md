# Issue #836 REPORT — graphwedge K_geo v22

## 1. Stage2 (4-card DDP)

| field | value |
|---|---|
| run_id | `stage2_78c61f22fc7b4f4cb5f905fdc5f305d6` |
| protocol | world 4, per-rank 1024, accum 1, global 4096, 1000/1000 epochs, seed 42 |
| exit / receipt | 0 |
| SID | `f7d1faf4dc33fce0a0e52db28b19d10311d54157171e851371bbbee4c90de270` |
| export check | rewritten from checkpoint, 67 items rotated, tokens_match |
| collisions L1/L2/L3 | `0.975106 / 0.355170 / 0.041927` |
| occupancy | `[247, 256, 256]` |
| l1_hard_er | `15.3925` |
| P / N / C | `0.091999 / 0.005977 / 2.16787` |
| kernel drift | **0.0** |

C3 gate: `allow=true`; quant `0.13169`, rank `11.8205` (diagnostics).

## 2. Stage3

| field | value |
|---|---|
| generation | `Dec-08-2026_00-03-51` |
| checkpoint sha | `68efd9ce7f131577e5f27cc3a1630ece6d08da5c96fe682a41016a55d1e4241e` |
| hits@10 / R@10 | **2,497 / 0.100799** |
| R@5 / NDCG@10 / NDCG@5 | `0.080656 / 0.073361 / 0.066875` |
| first loss L1/L2/L3/full | `12,474 / 7,727 / 1,268 / 806` |
| L2\|L1 / L3\|L2 | `0.371686 / 0.722599` |
| zero-hit L1/L2/L3/full | `0.503552 / 0.815477 / 0.866664 / 0.899201` |
| rank mismatches | `0` |
| archive_binding sha | `a30cee0170c91e5635ce130b23e561e089dbd32133d8e9527b5c92495ccf1ee7` |

## 3. Paired comparison (24,772 rows)

| reference | hits | Δ | win/loss |
|---|---:|---:|---:|
| #501 | 2,451 | **+46** | 508/462 |
| v21 #832 | 2,466 | **+31** | 457/426 |
| v11 #786 | 2,569 | **−72** | 380/452 |
| #604 | 2,611 | −114 | 400/514 |
| #579 | 2,610 | −113 | 394/507 |
| base_rq | 2,093 | +404 | 965/561 |
| R2 163 | 2,550 | −53 | 431/484 |
| R2 123 | 2,566 | −69 | 642/711 |

## 4. Stage4 / replay / R2

- Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
- Replay `reduction_match=true`, `sid_chain=PASS`.
- R2: **`r2:genrec/428/`**, 52 files (six-piece set verified).

## 5. Verdict

v22's manifold-gated blend lifts the wedge from v21's 2,466 to **2,497** (+31) and gives the family's best
L3|L2 (0.7226) and l1_hard_er (15.39), but does not fully recover v11's 2,569: its L1 first-loss
(12,474) is still 283 above v11's 12,191. The target is numerically v11 (Procrustes 2.24e-10), so the
remaining difference is run/quantisation-level, not a formula difference; the #579 gap stays forbidden.
