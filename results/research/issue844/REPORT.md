# Issue #844 REPORT — graphrecip K_geo v23

## 1. Stage2

| field | value |
|---|---|
| run_id | `stage2_2a9c8e97e6b0424a886855bc812e6728` |
| protocol | world 4, per-rank 1024, accum 1, global 4096, 1000/1000, seed 42 |
| SID | `c321a59e24e48c16c1a664e1fc9dd312084b51975c615735a2eb7816a343148a` |
| collisions L1/L2/L3 | `0.975207 / 0.375630 / 0.051905` |
| occupancy | `[246, 255, 256]` |
| l1_hard_er | `18.9516` |
| P / N / C | `0.111053 / 0.005860 / 1.79491` |
| kernel drift | **0.0** |
| C3 gate | allow=true, **no warnings** (quant 0.0780, rank 7.088) |

## 2. Stage3

| field | value |
|---|---|
| generation | `Dec-08-2026_01-45-51` |
| checkpoint sha | `055de36f584bfc27d65458a47472b3c999379480af127fb16010c0125352d0d3` |
| hits@10 / R@10 | **2,289 / 0.092403** |
| R@5 / NDCG@10 / NDCG@5 | `0.074600 / 0.068187 / 0.062449` |
| first loss L1/L2/L3/full | `12,681 / 7,343 / 1,674 / 785` |
| L2\|L1 / L3\|L2 | `0.392689 / 0.647430` |
| rank mismatches | `0` |
| archive_binding sha | `83c8ed62d4afa4c1d3c958fc17c7df3c4f7f358573e058c219bad6ab987dd9a5` |

## 3. Paired comparison (24,772 rows)

| reference | hits | Δ | win/loss |
|---|---:|---:|---:|
| #719 seed a / b / c | 2,104 / 2,227 / 2,372 | +185 / +62 / −83 | 504/319 · 440/378 · 377/460 |
| v18 #818 | 2,313 | **−24** | 350/374 |
| v9 #772 | 2,266 | **+23** | 375/352 |
| #729 | 2,282 | **+7** | 373/366 |
| base_rq | 2,093 | +196 | 837/641 |
| R2 163 | 2,550 | −261 | 363/624 |
| R2 123 | 2,566 | −277 | 568/845 |

## 4. Stage4 / replay / R2

- Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
- Replay `reduction_match=true`, `sid_chain=PASS`.
- R2: **`r2:genrec/432/`**, 51 files (six-piece set verified).

## 5. Verdict

**PASS vs the frozen baseline** (2,289 > 2,234.33, +54.67), but 24 below v18. The target was
numerically v18, so the difference is run-level; recip's L2|L1 is the family's best (0.3927) and
L3|L2 the weakest (0.6474). No reruns/tuning per §19g.
