# Issue #1121 report - recip v50 nonzero-mode curvature heat kernel

## Status

**PASS (first-stage implementation/unit tests).** No training by issue boundary.

## Target

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq`
- Target: `results/research/issue1121/target/motif_recip_nonzeroheat_coords.npz`
- SHA-256: `7a469de9fbaba4a0ed9f6d2cf27ef860459157b9cdb40f7361596738eb7e60d9`
- Digest: `2bb1a119995a7ade5b9d8c5aefc878d4ec4842a17d7ceed6b71e9175ab1667c6`
- Rank: 32; valid: 2,052

## Spectrum and weights

| item | value |
|---|---:|
| zero modes (`|lambda|<=1e-8`) | 235 |
| nonzero modes | 1,817 |
| selected nonzero modes | 64 |
| zero weight | exactly `1.0` |
| nonzero weight range | `0.2418468753..0.9927487260` |
| nonzero lambda range | `0.0102542389..2.0000000000` |
| heat time | `0.7097252498` |

The v49 zero-mode degeneracy is removed: the active top-64 consists only of
nonzero modes, and `t` changes their weights. Zero modes remain in `H_t` with
unit weight.

## Verification

- `pytest_all.log`: **69 passed**
- `pytest_nonzeroheat.log`: 5 passed (target-specific)
- model `*.py` 4/4 byte-identical to frozen base
- graph `undirected.npz` SHA `21307d05...` unchanged
- zero-gate Phase 1 bitwise equality passes
- no Stage2/SID/Stage3/Stage4/R2/training

## Boundary

This issue is first-stage only. A later issue may authorize Stage2/Stage3.
