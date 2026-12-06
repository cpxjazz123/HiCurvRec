# Issue #710 report — SignedGeodesicRecipRQ

## Candidate

`stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_rq`, copied from the frozen
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`; baseline Git SHA and
per-file SHA-256 in `PROVENANCE.json`.

Mechanism: `c = 0.5*tanh(theta_c)`, theta init 0; target and VQ unchanged;
`exp_c` maps head output and target to a constant-curvature manifold; Huber on
the geodesic distance. `c=0` branch is the frozen component Huber bit for bit,
with a straight-through first-order curvature derivative so c can leave zero.

Tests: **44 passed**, including bitwise c=0 loss, nonzero theta gradient,
exp/log inverse, distance symmetry/nonnegativity/triangle inequality, antipodal
clamp, both curvature directions, five mutation checks; 4-rank gloo `DDP_OK`.

## Stage2

Official `stage2_46454e760b994e9895366ad28236ea7d`:

- 1000/1000 epochs, 4-rank DDP, seed 42.
- `c` init 0 → final **0.0002631575** (positive branch called 1,499 times;
  negative 0; zero branch 1,501). The curvature is effectively zero and its
  gradient vanishes after the first active epoch.
- SID `9a76402e…`, L3 collision 0.0486797, `l1_hard_er` 15.30758,
  occupancy 253/255/256, quant error 0.2285, effective rank 12.67 (warnings).
- Graph loss stable; no NaN.

## Stage3

Generation `Dec-06-2026_11-02-24`, 150/150 epochs, 4 ranks, beam 20:

| metric | value |
|---|---:|
| hits | **2,105** |
| R@10 | 0.0849749717 |
| vs S(recip)=2,162 | **−57** |
| vs baseline 2,132 | −27 |
| vs base_rq 2,093 | +12 |
| vs R2 163 2,550 | −445 |
| vs R2 123 2,566 | −461 |

Paired vs baseline: 380 gained / 407 lost. First loss: L1 13,703 / L2 7,397 /
L3 881 / full SID 686; conditional L2|L1 0.3317, L3|L2 0.7601; zero-hit shares
0.5532 / 0.2986 / 0.0356 / 0.0277.

Stage4 `audit_20261206T001105Z`: PASS, archive_ready=true, issues=[].
R2: **`r2:genrec/374/`** (49 files, six-piece layout).

## Verdict

The mechanism does not activate: `c` is 2.63e-4 and its gradient is zero after
the first active epoch; this is the `c≈0` negative branch defined by the issue.
Stage3 is 57 below S(recip) and 27 below the frozen baseline. No tuning/rerun.
