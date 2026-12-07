# Issue #840 REPORT — graphm3 K_geo v23

## 1. Stage2

| field | value |
|---|---|
| run_id | `stage2_1b0ea505654247c9a775cc3b706c3112` |
| protocol | world 4, per-rank 1024, accum 1, global 4096, 1000/1000, seed 42 |
| SID | `2dde0aa605a1d447337a8f0fbc965419593035be75cd113a5b2b9a53a8132b2f` |
| collisions L1/L2/L3 | `0.975610 / 0.429752 / 0.079016` |
| occupancy | `[242, 256, 256]` |
| l1_hard_er | `13.2553` |
| P / N / C | `0.091313 / 0.006889 / 2.24832` |
| kernel drift | **0.0** |
| C3 gate | allow=true, **no warnings** (quant 0.0594, rank 4.184) |

## 2. Stage3

| field | value |
|---|---|
| generation | `Dec-08-2026_01-12-45` |
| checkpoint sha | `aeb1bfc435920c0743027a286364b42bebfe69fcaf7a9a6d6260345851badc77` |
| hits@10 / R@10 | **2,414 / 0.097449** |
| R@5 / NDCG@10 / NDCG@5 | `0.077345 / 0.071436 / 0.064917` |
| first loss L1/L2/L3/full | `12,292 / 8,174 / 1,047 / 845` |
| L2\|L1 / L3\|L2 | `0.345032 / 0.756851` |
| rank mismatches | `0` |
| archive_binding sha | `5ce90947e72804f8a98af56a7a99b4be1c36539e8ab3a964a01c9ce2e0d7f887` |

## 3. Paired comparison (24,772 rows)

| reference | hits | Δ | win/loss |
|---|---:|---:|---:|
| #653 seed a / b / c | 2,367 / 2,237 / 2,300 | +47 / +177 / +114 | 443/396 · 533/356 · 485/371 |
| v13 #797 | 2,344 | **+70** | 441/371 |
| v22 #838 | 2,254 | **+160** | 513/353 |
| v7 #763 | 2,377 | **+37** | 456/419 |
| #579 | 2,366 | **+48** | 427/379 |
| base_rq | 2,093 | +321 | 912/591 |
| R2 163 | 2,550 | −136 | 429/565 |
| R2 123 | 2,566 | −152 | 622/774 |

## 4. Stage4 / replay / R2

- Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
- Replay `reduction_match=true`, `sid_chain=PASS`.
- R2: **`r2:genrec/431/`**, 52 files (six-piece set verified).

## 5. Verdict

**PASS**: 2,414 > baseline 2,301.33 (+112.67), > v13 (2,344, +70) and **> v7 (2,377, +37)**. The
alpha-gated centering recovered v13's target bitwise and the frozen Stage3 run improved it by 70
hits. The best graphm3 single-kernel result in this line; the R2 euclidean baselines (2,550/2,566)
remain 136/152 ahead and are not a kernel comparison.
