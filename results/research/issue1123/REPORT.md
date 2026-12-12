# Issue #1123 report - recip v51 component heat + active zero-mode mean

## Status

**PASS (first-stage implementation/unit tests).** No training by issue boundary.

## Target

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v51_compheat_rq`
- Target: `results/research/issue1123/target/motif_recip_compheat_coords.npz`
- SHA-256: `71466f04312e30ec0c1f6404eff8887e6129c27037d6a1ce7a96bdd6c3eb7556`
- Digest: `d7c01be6a10ca6dc45070934c6e6f08ad84569abf69f648218773801eae349a3`
- Rank 32; valid 2,052; 235 weak components.

## Components and beta

| item | value |
|---|---:|
| components | 235 |
| beta_min / beta_max / mean | `0.0 / 0.3333333333 / 0.0090739807` |
| beta=0 components | 223 |
| heat time | 0.7097252498 |
| kappa_mean | 0.3428773559 |

The `beta=0` rows are the explicit active component mean; they are not dropped.
The largest components have nonzero component heat contributions.

## Verification

- `pytest_all.log`: **70 passed**
- 6 target-specific tests: component count, per-component PSD, beta range,
  beta=0 mean identity, zero-gate bitwise, target/wiring/source boundaries.
- model `*.py` 4/4 byte-identical to frozen base
- graph `undirected.npz` SHA unchanged
- no Stage2/SID/Stage3/Stage4/R2/training
