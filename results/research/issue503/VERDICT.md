# Issue #503 verdict — joint triangle + open-wedge diffusion (`graphm3w`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_a36a19f8785b422bb2af670335b756c2` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `29d7952f572ac945929c20e399cdb2373b7ec354f371665eb794743fb73dcfa5` |
| collision / occupancy | `0.044044` / `248·256·256` |
| SID gate | `allow=true` (quant `0.0793` in band, rank `7.27`, no warnings) |
| Stage3 generation | `Dec-02-2026_23-09-30`, 150/150 epochs, beam 20, seed 42 |
| Stage4 | `PASS`, `archive_ready=true`, `issues=[]` |
| replay | 13/13 PASS |
| R2 | `r2:genrec/210/` (46 files) |
| `test_R@5` / `test_R@10` | `0.079122` / `0.097974` (2,427 hits) |

## Paired differences on the same rows

| reference | R@10 | hit difference | pp difference | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| `base_rq` | 0.084491 | **+334** | **+1.348** | 911 / 577 |
| `graphm3` (triangle) | 0.099629 | **−41** | −0.166 | 432 / 473 |
| `graphwedge` (open wedge) | 0.098942 | **−24** | −0.097 | 447 / 471 |
| `graphm4` | 0.093089 | +121 | +0.489 | 570 / 449 |
| `graphm34` | 0.093896 | +101 | +0.408 | 465 / 364 |
| `graphffl` | 0.093008 | +123 | +0.497 | 512 / 389 |
| `graphrecip` | 0.086065 | +295 | +1.191 | 646 / 351 |
| R2 163 | 0.102939 | −123 | −0.497 | 409 / 532 |
| R2 123 | 0.103585 | −139 | −0.561 | 620 / 759 |

First failure `L1/L2/L3/full` = `11,726 / 8,558 / 1,241 / 820`; conditional
`L2|L1 = 0.3440`, `L3|L2 = 0.7235`, `full|L3 = 0.2525`; `l1_hard_er = 21.273`
(`p_pos = 0.12143`, `p_neg = 0.005708`); zero-hit share by level
`L1 0.4734 / L2 0.8188 / L3 0.8689 / full 0.9020`.

## Mechanism intermediates

- triangle edges 73,447; wedge edges 115,364; union 115,364 = all real edges
  (share 1.0, zero virtual chords); valid 9,913 / masked 9 → coverage 99.91%;
  target `motif_m3w_coords.npz` sha256 `bb69d10b…`.
- SID catalogue: distinct L2 prefixes 6,275, distinct L3 triples 9,485,
  L3 refinement gain 0.8861 bits; prefix entropy `7.552 / 12.291 / 13.178`.
- fit audit: `audit_loss = 0.069306`, `audit_swap_delta = 4.91e-05`,
  target coverage `0.999093`.

## Hypothesis outcome

| id | statement | status | evidence |
|---|---|---|---|
| H39 | Joint beats both singles | **REFUTED** | 2,427 vs 2,468 (m3) and 2,451 (wedge) |
| H40 | Joint lands between wedge and m3 | **REFUTED** | 0.097974 is below both |
| H41 | Joint collapses toward `graphm34` (0.093896) | **REFUTED** | +101 hits above `graphm34` |

## Knowledge increment

Equal-weight mixing of two orthogonal real-edge motifs is **sub-additive**: the
joint lands 24 hits below the wedge and 41 below the triangle, while staying
above every other motif and above the earlier mixed `graphm34`. Row-level
complementarity (486/503 swaps) does not translate into coordinate-level
additivity — averaging two diffusion operators pulls both signals toward a
compromise. Fixed 0.5/0.5 mixing is therefore closed as a route; any further
combination must be gated/learned (or kept as separate readout channels) rather
than averaged.

The full series now ranks: `graphm3` 0.099629 > `graphwedge` 0.098942 >
**`graphm3w` 0.097974** > `graphm34` 0.093896 ≈ `graphm4` 0.093089 ≈
`graphffl` 0.093008 > `graphrecip` 0.086065 > `base_rq` 0.084491; all below
R2 163.
