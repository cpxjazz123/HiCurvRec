# Issue #501 verdict — induced open-wedge (P3) motif diffusion (`graphwedge`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_d61a8a442ed145eda6d054d2cab4c3c3` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `38e0f2c482448fb5e4645fe4354623380efe9c851e7a9bbaff4c128a4b109610` |
| collision / occupancy | `0.025801` / `251·256·256` |
| SID gate | `allow=true` (quant `0.1071` — warning above the 0.100 diagnostic band; rank `7.81`) |
| Stage3 generation | `Dec-02-2026_22-41-45`, 150/150 epochs, beam 20, seed 42 |
| Stage4 | `PASS`, `archive_ready=true`, `issues=[]` |
| replay | 13/13 PASS |
| R2 | `r2:genrec/208/` (46 files) |
| `test_R@5` / `test_R@10` | `0.079122` / `0.098942` (2,451 hits) |

## Paired differences on the same rows

| reference | R@10 | hit difference | pp difference | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| `base_rq` | 0.084491 | **+358** | **+1.445** | 921 / 563 |
| `graphm3` (closed triangle) | 0.099629 | **−17** | **−0.069** | 486 / 503 |
| `graphm4` (4-ring, virtual) | 0.093089 | +145 | +0.585 | 554 / 409 |
| `graphffl` | 0.093008 | +147 | +0.593 | 539 / 392 |
| `graphrecip` | 0.086065 | +319 | +1.288 | 633 / 314 |
| R2 163 (`graphcoord`) | 0.102939 | −99 | −0.400 | 449 / 548 |
| R2 123 (`beh_rq`) | 0.103585 | −115 | −0.464 | 636 / 751 |

First failure `L1/L2/L3/full` = `12,807 / 7,965 / 887 / 662`; conditional
`L2|L1 = 0.3343`, `L3|L2 = 0.7782`, `full|L3 = 0.2127`; `l1_hard_er = 16.382`
(`p_pos = 0.09394`, `p_neg = 0.005734`); zero-hit share by level
`L1 0.5170 / L2 0.8385 / L3 0.8743 / full 0.9011`.

## Mechanism intermediates

- undirected real edges 115,364; every edge carries a positive open-wedge weight
  (share 1.0), mean 191.58, max 1,212; valid 9,913 / masked 9 → **coverage 99.91%**;
  target `motif_wedge_coords.npz` sha256 `2b11bac6…`.
- SID catalogue: distinct L2 prefixes 6,802, distinct L3 triples 9,666,
  L3 refinement gain 0.7376 bits; prefix entropy `7.590 / 12.481 / 13.219`.
- fit audit: `audit_loss = 0.212173`, `audit_swap_delta = 4.81e-05`,
  target coverage `0.999093`.

## Hypothesis outcome

| id | statement | status | evidence |
|---|---|---|---|
| H36 | Real-edge open wedges at 99.9% coverage beat `graphm3` | **REFUTED** | 2,451 vs 2,468 hits (−17, −0.069 pp) |
| H37 | Coverage helps but closure still dominates: wedge between `graphm4` and `graphm3` | **SUPPORTED** | 0.098942 between 0.093089 and 0.099629 |
| H38 | An open structure carries no usable signal (≤ `graphm4`) | **REFUTED** | +145 over `graphm4`, +358 over `base_rq` |

## Knowledge increment

Real-edge near-full coverage recovers almost all of the closed-triangle gain:
the wedge is the **second-best** single motif and misses the triangle by only 17
hits. Coverage and closure are now separated: high coverage on real edges is
worth ~+1.45 pp over `base_rq`, while closure itself is worth the remaining
~0.07 pp. The motif ordering is `graphm3` 0.099629 > **`graphwedge` 0.098942** >
`graphm34` 0.093896 ≈ `graphm4` 0.093089 ≈ `graphffl` 0.093008 > `graphrecip`
0.086065 > `base_rq` 0.084491; all remain below R2 163. Any further single-motif
work must add orthogonal closed-edge information on top of the wedge rather than
search another sparse motif.
