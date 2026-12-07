# Issue #848 REPORT — graphffl K_geo v23 (directed)

## 1. Stage2

| field | value |
|---|---|
| run_id | `stage2_bd6f081ec34c49bb968de9fcb4b30b71` |
| protocol | world 4, per-rank 1024, accum 1, global 4096, 1000/1000, seed 42 |
| SID | `0679167b04acbfec159b6f935f8827045a212bd0ad5d7853f4f5ddd79cfb62c4` |
| collisions L1/L2/L3 | `0.974400 / 0.268494 / 0.024995` |
| occupancy | `[254, 256, 256]` |
| l1_hard_er | `11.2370` |
| P / N / C | `0.058978 / 0.005249 / 2.86964` |
| kernel drift | **0.0** |
| C3 gate | allow=true (quant 0.1099 warning; rank 7.736) |

## 2. Stage3

| field | value |
|---|---|
| generation | `Dec-08-2026_02-23-32` |
| checkpoint sha | `3e815650f32bc705e2db9e98f565bb3a41f652fc240e258705bd543c389c0aaf` |
| hits@10 / R@10 | **2,292 / 0.092524** |
| R@5 / NDCG@10 / NDCG@5 | `0.075044 / 0.069756 / 0.064159` |
| first loss L1/L2/L3/full | `13,600 / 7,493 / 691 / 696` |
| L2\|L1 / L3\|L2 | `0.329305 / 0.812177` |
| rank mismatches | `0` |
| archive_binding sha | `fee20519f808e14864a0fe9e52175db36dfd02670a99666df803d2636dfaf8fd` |

## 3. Paired comparison (24,772 rows)

| reference | hits | Δ | win/loss |
|---|---:|---:|---:|
| #700 seed a / b / c | 2,307 / 2,206 / 2,324 | −15 / +86 / −32 | 415/430 · 459/373 · 401/433 |
| v18 #822 | 2,306 | **−14** | 376/390 |
| v9 #774 | 2,437 | **−145** | 331/476 |
| #683 | 2,321 | **−29** | 435/464 |
| base_rq | 2,093 | +199 | 830/631 |
| R2 163 | 2,550 | −258 | 349/607 |
| R2 123 | 2,566 | −274 | 555/829 |

## 4. Stage4 / replay / R2

- Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
- Replay `reduction_match=true`, `sid_chain=PASS`.
- R2: six-piece set (see `R2_UPLOAD.log`).

## 5. Verdict

**PASS vs the frozen baseline** (2,292 > 2,279, +13) but below v18 (−14) and v9 (−145). The target
was bit-identical to v20/v9, so the gap is run-level; ffl v23 has the family's best L3/full
first-losses (691/696) and worst L1 (13,600). No reruns/tuning per §19g.
