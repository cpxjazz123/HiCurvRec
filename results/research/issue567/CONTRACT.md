# Issue #567 contract — MultiScaleCurvKernelRQ

## Target root cause

The previous internal-curvature quantizers failed by coupling curved residuals
to route scales and hard codebook assignment.  The fix moves the calibrated
geometry outside the quantizer: a curvature-adapted geodesic diffusion kernel
changes only the regression target, while the #501 model and target reader stay
byte-identical.

## Causal path

motif graph -> #550 scale-invariant `curvdiff` calibration (`c*`, `Y*`) ->
non-zero-edge geodesic distances `D_c*` -> Gaussian kernel with
`tau=max|c*|`, `sigma_coarse=Q50(D_c*), sigma_fine=Q25(D_c*)` -> reweighted motif adjacency -> rank-32
diffusion coordinates -> `target_identity.json` -> #501 RQ-VAE linear readout.

At `c*=0` every edge weight is exactly one; target rows are identical to #501.

## Frozen protocol

- Four-card DDP, 1024 rows/rank, global 4096, 1000 epochs, seed 42, KMeans
  `random_state=42`.
- Copy source `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; `model/`,
  `graphcoord.py`, `graphcoord_reference.py`, `graphwedge.py` byte-identical.
- No `beh` positive/negative pairs, no full-graph co-occurrence diffusion, no
  retry, seed, ablation, or reference retraining.

## Acceptance sequence

1. Tests: exact zero-curvature kernel/target equivalence, positive finite
   weights, geometry identities, calibration gradcheck, same-degree topology,
   mutation, real four-rank smoke.
2. Stage2 SID and quality record.
3. Existing SID gate; `allow=true` mandatory.
4. Stage3 T5 four-card, 150 epochs, seed 42, beam 20, same-run trace.
5. Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
6. Paired report; gate A is `test_R@10 >= 2481`.

## Stop rule

A gate refusal is final for this issue.  No Stage3, Stage4, R2, or retraining is
performed after a rejection.
