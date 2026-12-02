# Issue #529 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_geosplit_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `geoalign.py` from the verified
#528 tree.

## Root cause and contract
- Diagnosis: #528's dual full/prefix supervision forced `head(q3) ≈ 0`; popular
  core items collapsed into the same (L1,L2,L3) bucket and 1,497 rows died at the
  4th code (`results/research/issue529/DIAGNOSIS.md`).
- Mechanism/protocol: `results/research/issue529/CONTRACT.md`; hypotheses
  `HYPOTHESES.json`.

## Implementation
- Prefix-only geodesic motif supervision (`q1+q2`), `alpha` lr `20·LR`, wd 0.
- `leaf = encoded − (q1+q2).detach()`; unit cosine `relu(cos)^2` dispersion over
  same-(L1,L2) pairs only, `λ=0.5`, scale-free.
- `return_parts` exposes tokens, prefix, quantized and `encoded`; the default numeric
  path is bit-identical (`test_return_parts_is_bit_identical_to_the_default_path`).
- Encoder / RQLayer (incl. L3 Sinkhorn) / decoder untouched.

## Tests and mutation coverage
- `python3.9 -m pytest tests -q` -> **58 passed** (4 new GeoSplit tests: gradient
  isolation, bucket/scale invariance, tangential gradient, prefix-only source).
- Four-rank smoke: `DDP_OK world=4 loss=1.96081972 aux=1.38422191 head_diff=0 curv_diff=0`.
- Mutations and detectors: `results/research/issue529/MUTATIONS.md`.

## Provenance
`results/research/issue529/PROVENANCE.json`.

## Stage2 formal run (2026-12-03T08:45–08:46)
- dispatch/run `stage2_343ae13115de4fd8b15c6013b83a5623`, four ranks, 1000 epochs,
  exit 0, wall 60.5 s; source digest `81faf0c3...`; smoke PASS.
- SID sha256 `e725d6d2544fc547c549945aca4edc23bdaae03e8de1fbe15f75d4815c0930b2`;
  trainer collision **0.150272** == exported raw tokens; layered `l3_collision`
  0.150171; occupancy **3 / 255 / 256**.
- **L1 collapsed to 3 codes (max bucket 9,876)**. The two auxiliary gradients
  reorganised the encoder: the scale-free leaf repulsion rewards large same-prefix
  buckets, so the cheapest descent path is to merge the L1 partition while L2/L3
  carry the prefix information. `max_collision_bucket` =
  `results/research/issue529/stage2_collision_stats.json`.
- endpoint curvature `c = [-0.4982,-0.4982,-0.4862,-0.4801]` (negative boundary),
  diameter ratio 0.9878–0.9906; `audit_loss = audit_loss_prefix 0.119260`,
  `audit_leaf_disp 0.026814`, swap 6.320e-5; rank diffs 0.0.
- SID gate: `allow=true` but two WARNINGs — quant_error 0.1055 (> 0.100) and
  effective rank 13.03 (> 8.0); collision 0.1502 < 0.40.

## Stage3 started
- variant `TIGER_2018_graphm3_geosplit_rq`; four ranks, pid 1704656.
