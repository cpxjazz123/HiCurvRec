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
