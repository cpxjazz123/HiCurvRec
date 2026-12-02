# Issue #532 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvspec_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; verified `geoalign.py` reused.

## Root cause and contract
- Diagnosis: median-scale radii 100–300 saturate curvature, pointwise alignment gives
  no ∂L/∂c, and dual full/prefix 32-dim supervision forces head(q3)≈0
  (`results/research/issue532/DIAGNOSIS.md`).
- Mechanism/protocol: `CONTRACT.md`; hypotheses `HYPOTHESES.json`.

## Implementation
- `curvspec.py`: RMS band scale; `phi(x)=asinh(r/sigma)/(r/sigma)*x/sigma`; motif-edge
  curvature loss (4,096 weight-sampled edges, alpha only, ridge 1e-3); spectral-band
  alignment (block 0 = 0.75 full + 0.25 prefix; blocks 1–3 full only; /4).
- Trainer: alpha lr 5e-3 wd 0; head lr 1e-3; aux = w(t)·align + 0.05·L_curv;
  cold start exact baseline; DDP broadcast/all-reduce/clip; audit records the full,
  block-0 and high-band losses, edge geodesic², occupancy, max collision bucket.
- `return_parts` exposes tokens, prefix, quantized and encoded; default path
  bit-identical.

## Tests and mutation coverage
- `pytest tests -q` -> **61 passed** (7 new CurvSpec tests: phi/closed-form/extremes,
  c=0 exact Huber and weights, three-state sign probe, curvature isolation, prefix
  block-0 only, return_parts identity).
- Four-rank smoke: `DDP_OK world=4 loss=1.95361638 aux=1.02405286 head_diff=0 curv_diff=0`.
- Mutations: `MUTATIONS.md`.

## Provenance
`results/research/issue532/PROVENANCE.json`.

## Engineering fault in dispatch stage2_71d6fb5ca16d4b8abb64edab23906024
The one-epoch entry smoke failed: the head-meta builder still read `geohead.tau`
from the #528 head, which CurvSpecHead does not have (it exposes `sigma`). Fixed to
store `sigma` and added a wiring test that the trainer never references `tau`.
The dispatch is superseded and is not a formal run.

## Engineering fault in dispatch stage2_ce2e542ba65944e583461f4337203a0b
The staged source tree resolved `graphcoord.repo_root` to `results/`, so the motif-edge
sampler looked for `results/assets/...` and the ranks aborted at construction. Fixed by
passing the trainer's `REPO_ROOT` explicitly into `sample_motif_edges` and adding a
regression test. The dispatch is superseded and is not a formal run.
