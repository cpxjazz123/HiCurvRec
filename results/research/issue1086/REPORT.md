# Issue #1086 report - m4 v1 implementation

Built `stage2_RQ-VAE/TIGER_2018_graphm4_v1_l3bias_rq` by copying the frozen
`euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq` tree.  The copied
`model/*.py` is 4/4 byte-identical; only the mechanism, trainer wiring, identity
and tests were added.

## Mechanism

- `v26_l1assign.py`: two-scale graph bias on layer 0, strength 0.1, using the
  Phase-1 m4 target and canonical graph.
- `v1_l3bias.py`: L3 curvature-neighbourhood bias on layer 2, `λ3=0.1`; `ctx`
  comes from the m4 `issue553` kernel and `T_on`.  No residual loss.
- Single gate: `g=0` or all-zero curvatures leaves the Phase-1 target and both
  wrappers off.
- No recip path, no per-motif branch, no forbidden curvature source.

## Verification

| check | result |
|---|---|
| candidate pytest | **57 passed** |
| DDP gloo 4-rank | `DDP_OK world=4` |
| g=0 target | bitwise Phase 1 |
| g=0.1 kernel | positive, symmetric, zero diagonal |
| export-load | passed |
| model diff | 4/4 identical |

No Stage2/SID/Stage3/Stage4/R2 and no training.  Evidence: `target_identity.json`,
`BASELINE_MANIFEST.json`, `TEST_LOG.txt`, `pytest_candidate.log`,
`ddp_smoke.log`, `MUTATIONS.md`.
