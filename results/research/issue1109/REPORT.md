# Issue #1109 report - v43 repair and alignment stop

## Repairs

- **Step 0**: single-GPU (`cuda:0`) issue729 `curvdiff_mixed` calibration,
  3000 steps, seed 42, same recip forward graph.  New target:
  `results/research/issue1109/calibration/motif_recip_mixed_coords.npz`,
  SHA `5bbe839d...`, digest `c5b83b04...`, valid 2,052.
  New c:
  `(-0.99418086, -0.99426556, 0.48749238, 0.19305314)`;
  new scales:
  `(0.82127339, 0.68646026, 0.99294603, 0.99138278)`.
  Held-out SVD32 gain: log distortion `0.25797 -> 0.00313`
  (`+0.25484`); relative error `1.19198 -> 0.04927`.
- **L3-only**: `RQLayer` assigns `level=1,2,3` and enables
  `use_mixed_selection` only on level 3.  L1/L2 use `_euclidean_distances`.
- **Target wiring**: trainer uses the Step 0 target and identity, not
  issue956/Phase 1 k64.
- **Zero-curvature control**: L3-only `c=0` uses the original squared
  Euclidean formula; tests compare it bitwise with the Phase 1 L3 VQLayer.
- **Alignment diagnostic**: `alignment_diag.py` compares the frozen Phase 1
  L3 residual blocks with the Step 0 target blocks.

## Alignment result: STOP

The diagnostic fails all alignment checks:

- residual block norms `0.0451-0.0462` versus target norms `1.156-2.006`;
- all four residual blocks best correlate with target block **3**;
- diagonal block-norm correlations
  `[0.1605, -0.0783, 0.1895, 0.1005]`; block 2 is negative;
- corresponding top-4 subspace mean angles are `42-46` degrees.

See `ALIGNMENT.md` and `alignment.json`.  Per the issue's stop rule, the
mixed-curvature selection direction is terminated.  The implementation is
historical evidence only and must not enter Stage2/Stage3.

## Verification

- Candidate tests: **76 passed** (`TEST_LOG.txt`).
- Four-rank gloo: `DDP_OK world=4`.
- `model/model.py`, `model/utils.py`, `model/__init__.py` unchanged; only
  `model/layers.py` differs (`MODEL_DIFF.json`).
- Codebooks `(256,256,256)`; target SHA/digest recorded.
- No Stage2/SID/Stage3/Stage4/R2/replay/second seed.
