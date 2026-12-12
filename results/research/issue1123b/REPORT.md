# Issue #1123b report - symmetric zero-mode-preserving component heat

## Status

**PASS (first-stage implementation/unit tests).** No training by issue boundary.

## Target

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v51b_zeromode_rq`
- Target: `results/research/issue1123b/target/motif_recip_zeromode_coords.npz`
- SHA-256: `a89e8ef2a8999dcaf651e245f6193a83f48b5918b08784a622e0963fdeb296a5`
- Digest: `4e7792eeed276bf4a2e77fd0c957b160b6804535306ed1622a768bdcdf7cba30`
- Rank 32; valid 2,052; 235 components.

## Zero-mode / beta

| item | value |
|---|---:|
| `P0` error before standardize | `2.439456e-14` |
| `P0` error after standardize | `2.411960e-14` |
| beta min / max / mean | `0 / 0.3333333333 / 0.0090739807` |
| beta=0 components | 223 (Phase 1 rows preserved) |
| heat time | 0.7097252498 |

## Verification

- `71 passed` full tree; 7 target-specific tests.
- old uniform-mean formula is explicitly constructed and fails the `P0`/identity
  regression, while the new formula passes.
- target SHA/digest reproducible by `build_target.py`.
- model 4/4; codebook 256; graph A/L unchanged.
- no Stage2/SID/Stage3/Stage4/R2/training.
