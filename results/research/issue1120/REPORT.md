# Issue #1120 report - recip v49 curvature heat-kernel operator

## Status

**REJECTED at the first-stage whitebox gate.** The implementation is mathematically
well-formed but the requested top-64 heat subspace on the frozen reciprocal graph
is degenerate: the graph has 235 weak components and the top-64 Laplacian
eigenspace is entirely zero modes. Heat time `t` has no effect on the target
(`max|weight-1| = 2.00e-15`, `t`-effect `8.88e-16`).

## Built artifacts

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v49_heatkernel_rq`
- Target identity: `results/research/issue1120/target/target_identity.json`
- Target SHA: `24f9749304e0ce77efda047841801a5038fc2ff8db86e086a10b7b0b846b5f21`
- Target digest: `57fd533be40127548aef15c813e46e896469ecfad08073b2732e4d67a7e5d76c`
- Formula: `S=D^-1/2 A D^-1/2`, `L=I-S`, `t=exp(-kappa_mean)`,
  `H_t=exp(-tL)`, top-64, rank 32, Phase 1 standardization/seed.

## Checks

| check | result |
|---|---|
| tree tests | `68 passed` |
| zero gate bitwise Phase 1 | pass |
| `H_t` symmetric/PSD/finite | pass |
| target shape rank 32 / valid 2,052 | pass |
| model files 20/20? | `model/*.py` 4/4 byte-identical |
| graph/input SHA unchanged | pass |
| degeneracy gate | **FAIL** (235 components >= top-64) |

## Boundaries

- No Stage2, SID export, Stage3, Stage4, R2, replay, or training.
- No parameter/gain/top-k scan and no per-motif branch.
- Target is historical evidence only; not wired for a run.
