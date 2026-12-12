# Issue #1128 contract - L1-only curvature coarsening

## Mode / scope

- `INFRA_MODE = FROZEN`; no public Infra/assets/Stage2/Stage3 entry changes.
- First-stage only: target + hierarchical loss wiring + unit tests; **no training**.
- Source: `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v53_coarseL1_rq`.

## Frozen targets

For each weak component (235 total):

```
G_C=(1-beta_C)I+beta_C exp(-t L_C)
Z1=G_C(G_C Z_C)   # only L1 is coarsened
Z2=Z_C            # full Phase1
Z3=Z_C            # full Phase1
```

`beta_C=mean|kappa_C|/(1+mean|kappa_C|)`, `t=exp(-kappa_mean)`.
`Z2` and `Z3` are bitwise identical. `beta=0` makes all three `Z` bitwise;
kappa=0 loads Phase 1 for all three.

## Hierarchical prefix loss

`Q1/Q2/Q3` from hard tokens, shared `head`; L1/L2 only beta>0 rows, L3 all
valid; equal 1/3; graph ramp 501-1000 and final weight 0.02 unchanged.

## Requirements

| item | value |
|---|---|
| components | 235 |
| beta rows | 1,563 |
| valid / rank | 2,052 / 32 |
| P0 error Z1 | `< 1e-10` |
| `Z2/Z3` | bitwise Phase1 Z |
| target SHA/digest | record in identity |
| model / codebook | 4/4; 256 |
| training | forbidden |

## Specification note

`G²=G(GZ)` is exact. The v52 note remains: `G²=exp(-2tL)` only at beta=1;
actual beta diff `3.058336`, synthetic beta=1 diff `1.485e-13`.
