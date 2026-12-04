# Issue #604 contract - OrthoGeoSpecRQ

## Frozen protocol
- Gate A `graphwedge`; gate B `graphm3` only after A passes.
- Stage2: four ranks, global batch 4096, 1000 epochs, seed 42.
- Stage3: 150 epochs, seed 42, beam 20, same-run trace.
- Stage4: PASS, `archive_ready=true`, `issues=[]`; R2 six-piece archive.
- No behavior supervision, no full-graph diffusion, no fixed single curvature,
  no changes to frozen `model/layers.py` / `model/model.py`.

## Acceptance
- A: Stage3 R@10 >= 2,481 hits.
- B: Stage3 R@10 >= 2,468 hits.
