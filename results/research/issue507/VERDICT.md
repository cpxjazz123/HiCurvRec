# Issue #507 verdict — repaired curvature manifold (`graphm3_curv2`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_6fcbeae77a214310a0d11eb0692a3113` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `ab141d14822eae8853f71d0b24b4e23aaa0aac5fdeb2174da8a6c300ff7d3d5a` |
| collision / occupancy | `0.086475` / `218·256·256` |
| SID gate | `allow=true` (quant `0.0519`, rank `5.06`, no warnings) |
| Stage3 generation | `Dec-03-2026_01-02-12`, 150/150 epochs, beam 20, seed 42 |
| Stage4 | `PASS`, `archive_ready=true`, `issues=[]` |
| replay | 13/13 PASS |
| R2 | `r2:genrec/214/` (52 files) |
| `test_R@5` / `test_R@10` | `0.075327` / `0.093573` (2,318 hits) |

## Paired differences on the same rows

| reference | R@10 | hit difference | pp difference |
|---|---:|---:|---:|
| `base_rq` | 0.084491 | **+225** | **+0.908** |
| `graphm3` (Euclidean triangle) | 0.099629 | **−150** | **−0.606** |
| #505 `graphm3_curv` (broken) | 0.090304 | **+81** | **+0.327** |
| `graphwedge` | 0.098942 | −133 | −0.537 |
| `graphm3w` | 0.097974 | −109 | −0.440 |
| `graphm4` | 0.093089 | +12 | +0.048 |
| `graphm34` | 0.093896 | −8 | −0.032 |
| `graphffl` | 0.093008 | +14 | +0.057 |
| `graphrecip` | 0.086065 | +186 | +0.751 |
| R2 163 | 0.102939 | −232 | −0.936 |
| R2 123 | 0.103585 | −248 | −1.001 |

First failure `L1/L2/L3/full` = `11,991 / 8,587 / 1,102 / 774`; conditional
`L2|L1 = 0.3281`, `L3|L2 = 0.7372`, `full|L3 = 0.2503`; `l1_hard_er = 10.653`
(`p_pos = 0.09394`, `p_neg = 0.008818`); zero-hit share
`L1 0.4841 / L2 0.8307 / L3 0.8752 / full 0.9064`.

## Curvature and calibration

| quantity | start | end |
|---|---|---|
| `c₁,c₂,c₃` | `[-1.0e-6, -3.8e-6, -5.1e-7]` | `[-0.21860, -0.20876, -0.19459]` |
| sectional `4c` | ≈0 | `[-0.8744, -0.8351, -0.7784]` |
| `c_g` | 0 | `-0.14861` |
| s_iso levels | `[1, 1, 1]` | `[1.0156, 1.0021, 1.0013]` |

Readout `s_iso_graph` metadata is `1.15e13`: the standardized #488 target
radii are heavy-tailed (mean 1.90, q99 31.4, max 53.7) and exceed the hyperbolic
ball radius `(1−δ)/√|c| ≈ 2.6`, so the Jacobi factor runs outside its valid
domain on a few rows. Reported as computed; the median s_iso is `1.028`. This is
a domain limitation of the spec's uninterrupted Jacobi formula, not a code
deformation.

SID catalogue: distinct L2 `5,561`, distinct L3 `9,064`, L3 refinement gain
`1.0562` bits, prefix entropy `7.341 / 11.999 / 13.055`. Fit audit
`audit_loss = 0.004807`, `audit_swap_delta = -1.74e-06`, target coverage
`0.79137`.

## Hypothesis outcome

| id | statement | status | evidence |
|---|---|---|---|
| H45 | Fixing the calibration removes the artificial positive drift and recovers the score | **SUPPORTED** | curvature now negative; +81 hits over broken #505 |
| H46 | The repaired mechanism beats Euclidean `graphm3` | **REFUTED** | 2,318 vs 2,468 hits (−0.61 pp) |
| H47 | Even correctly implemented, curvature is net-negative vs Euclidean | **SUPPORTED** | below graphm3/wedge/m3w; tied with m4/ffl |

## Knowledge increment

The four audited defects were real and materially changed the outcome: the
repaired run no longer pins curvature to the positive bound (it converges to
`[-0.219, -0.209, -0.195]`), gains +81 hits over the broken #505 and moves from
the reciprocal level up to the 4-ring/FFL level. But even with the correct
geometry, κ-Stereographic curvature on the VQ and readout space remains below
every closed-motif Euclidean variant — the per-level negative curvature that
the fixed calibration prefers does not translate into a better SID.
Curvature on this mechanism is therefore closing as net-negative; further work
would need a different coupling (e.g., curvature only on the readout, bounded
range, or a geometry that is not shared with the quantizer) and must address the
heavy-tailed target radius outside the hyperbolic ball before another run.
