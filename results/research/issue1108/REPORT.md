# Issue #1108 report - recip v43 mixed-curvature code selection

## Implemented change

New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v43_mixedselect_rq` copied from
the frozen recip k64 baseline.  Only `model/layers.py` changes:

- freeze the issue729 four-block calibration:
  `c=(-0.99433,-0.99415,0.49744,0.18547)`,
  `block_scales=(0.840536,0.687083,0.993526,0.991718)`;
- split the 32-d latent and each code into four 8-d blocks;
- use the exact issue729 `exp -> Möbius -> log` block geodesic for each block;
- select by `argmin sum_k d_k^2` in `VQLayer._distances`;
- keep the target, codebooks `(256,256,256)`, trainer, graph and calibration
  inputs unchanged;
- keep `KMeans` and residual initialisation Euclidean via
  `VQLayer._euclidean_distances` in `init_codebook`.

The calibrated block scales are used on the curved path.  At exactly
`c = (0,0,0,0)` the mixed function returns the original squared Euclidean
formula directly and bypasses the scales.  This is required for the issue's
"zero curvature = Phase 1" condition; using the calibrated scales at `c=0`
would instead be a scaled Euclidean distance and could change the argmin.

The 32-d production width is the only path that activates the mechanism.
Smaller diagnostic widths (including inherited tests with 8-d codebooks) use
the baseline Euclidean distance.

## Verification

- Candidate tests: **73 passed** (`TEST_LOG.txt`); new mixed-select tests cover
  zero-curvature bitwise equality and argmin, known hyperbolic/spherical
  distances, symmetry/non-negativity/finiteness, gradcheck, explicit argmin and
  forward indices, Euclidean KMeans initialisation, target SHA/digest, model
  file boundaries, source scan.
- Four-rank gloo: `DDP_OK world=4` (`ddp_smoke.log`).
- `model/__init__.py`, `model/model.py`, `model/utils.py`: byte-identical to
  baseline; only `model/layers.py` differs (`MODEL_DIFF.json`).
- Target: `results/research/issue956/graphrecip_k64_base_coords.npz`,
  SHA `e0bb9189...` and digest `49c1d01c...` unchanged.
- Codebooks: `(256,256,256)`.

## Boundaries

No Stage2, SID export, Stage3, Stage4, R2, replay or second seed was run.  This
is first-stage implementation + unit/DDP evidence only; downstream teams are
`full > 2,136` positive, `full <= 2,136` negative.
