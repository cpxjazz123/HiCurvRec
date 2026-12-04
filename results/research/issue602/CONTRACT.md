# Issue #602 contract - IsoCurvAssignRQ

## Frozen protocol
- Two gates: A `graphwedge`, then only after A, B `graphm3`.
- One formal run per gate; no seeds, ablations, or retrained references.
- Baseline: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; candidate only adds the
  orthogonal readout and the constant-curvature assignment cost.
- Stage2: four ranks, global batch 4096, 1000 epochs, seed 42; Stage3: 150 epochs,
  seed 42, beam 20, same-run trace; Stage4 audit PASS and R2 archive.

## Acceptance
- A: Stage3 test R@10 >= 2,481 hits.
- B: only if A passes, Stage3 test R@10 >= 2,468 hits.
- SID gate `allow=true`; no bypass.
