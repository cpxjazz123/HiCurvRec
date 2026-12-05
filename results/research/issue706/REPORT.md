# Issue #706 report — MagneticCurvRQ

## Candidate

`stage2_RQ-VAE/TIGER_2018_graphffl_magnetic_rq`, copied from the frozen
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; baseline Git SHA and per-file
SHA-256 are in `PROVENANCE.json`.

Mechanism: `A_s = W + W^T`, `S = sign(W - W^T)`,
`L_q = diag(A_s 1) - A_s exp(i 2*pi*0.25*S)`, top-16 complex eigenvectors,
real/imag → 32 coordinates, `c=0.5*tanh(theta_c)`, `alpha=clamp(theta_alpha)`,
`T=(1-alpha)T0+alpha*exp_c(R)`; `theta_alpha=theta_c=0` at init.

Tests: **45 passed**, including T0 bitwise equality at alpha=0, q=0 symmetric
real block, orientation-sensitive same-degree pair, Hermitian spectrum,
curvature identity/continuity, finite zero-row gradient, gate/curvature steps,
five mutation checks, and a 4-rank gloo DDP smoke (`DDP_OK world=4`).

## Stage2

Official `stage2_4a5c05dcae4543b0921a17ee1076bef8`:

- 1000/1000 epochs, 4-rank DDP, seed 42.
- **alpha final 0.5657051**, **c final 0.2960963**; both leave zero and have
  finite nonzero gradients.
- Graph loss stable through ramp; max 4.51e-4.
- SID `55056a6b…`, L3 collision 0.0857690, `l1_hard_er` 12.02861,
  5,581 L2 prefixes / 9,071 trigrams, occupancy 237/256/256,
  quant error 0.05449, effective rank 6.429.
- One implementation failure before this run (NaN `c` gradient from zero-norm
  rows) is recorded in `RUN_LOG.md`; fixed with a safe denominator plus test.

## Stage3

Generation `Dec-06-2026_10-36-09`, 150/150 epochs, 4 ranks, beam 20:

| metric | value |
|---|---:|
| hits | **2,328** |
| R@10 | 0.0939770709 |
| vs `S(ffl)=2,354` | **−26** |
| vs `baseline_ref=2,324` | +4 |
| vs #683 2,321 | +7 |
| vs base_rq 2,093 | +235 |
| vs R2 163 2,550 | −222 |
| vs R2 123 2,566 | −238 |

Pair rows vs #700 R3: 422 gained, 418 lost (net +4). First loss: L1 12,628 /
L2 7,924 / L3 1,053 / full SID 839; conditional L2|L1 0.3475, L3|L2 0.7505;
per-level zero-hit shares 0.5098 / 0.3199 / 0.0425 / 0.0339.

Stage4 `audit_20261205T234512Z`: PASS, archive_ready=true, issues=[].
R2: **`r2:genrec/373/`** (50 files, six-piece layout).

## Verdict

The mechanism is **active** (alpha 0.566, c 0.296) but the result is below the
calibrated gate by 26 hits. It beats the raw baseline by 4 and #683 by 7, but
does not pass ffl. This is a valid negative result; no tuning/rerun.
