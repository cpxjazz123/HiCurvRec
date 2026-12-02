# Issue #528 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_geoalign_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` at commit
`be0d1b6405e563c3bcef755db003944821432f14`.

## Root cause and contract
- Diagnosis: every verified curvature variant lost hits where it edited the Euclidean
  RQ-VAE backbone; curvature itself was already verified correct. This round moves the
  geometry to the readout only (`results/research/issue528/DIAGNOSIS.md`).
- Mechanism, causal path, falsifiable prediction and protocol:
  `results/research/issue528/CONTRACT.md`.
- Hypotheses `H1..H4`: `results/research/issue528/HYPOTHESES.json`.

## Implementation
- `geoalign.py`: 4×8 product manifold, `c_k = 0.5 tanh(alpha_k)`, three numeric
  branches (all-negative-exponent hyperbolic identity / 4th-order soft-clamped sphere /
  exact first-order Euclidean window), reference-diameter normalisation on 4,096 frozen
  pairs, dual-scale (full + prefix) block-scaled Huber alignment.
- `model/layers.py` + `model/model.py`: optional `return_parts` exposes the existing
  prefix `q1+q2`; the default numeric path and tokens are bit-identical
  (`test_return_parts_is_bit_identical_to_the_default_path`).
- `train_rqvae.py`: untouched encoder/RQLayer/decoder; geometry head outside the DDP
  model with broadcast init and gradient all-reduce; `alpha` in its own parameter group
  (`lr = 5·LR`, `weight_decay = 0`); dual-scale warm term (ramp 0→0.02, epochs 501–1000);
  audit records full+prefix losses, 4 curvatures, diameter ratios and cross-rank drift.
- `scripts/ddp_smoke.py`: four-rank gloo smoke for the geometry head.

## Tests and mutation coverage
- `python3.9 -m pytest tests -q` -> **54 passed** (13 new geometry/wiring tests).
- Four-rank smoke: `DDP_OK world=4 loss=1.96166527 aux=1.42650282 head_diff=0 curv_diff=0`.
- Mutations and detectors: `results/research/issue528/MUTATIONS.md`.

## Provenance
`results/research/issue528/PROVENANCE.json`: only `model/layers.py`, `model/model.py`,
`train_rqvae.py`, `scripts/ddp_smoke.py` changed vs the baseline; `geoalign.py`,
`geoalign_reference.py`, `tests/test_geoalign.py` added.
