# Issue #606 contract - StagedOrthoGeoSpecRQ

- Gate A `graphwedge`; gate B `graphm3` only after A.
- Stage2: 4 ranks, global 4096, 1000 epochs, seed 42; `RAMP_START_EPOCH=500`,
  `ORTH_START_EPOCH=750`.
- Stage3: 150 epochs, seed 42, beam 20, same-run trace.
- Stage4 PASS / `archive_ready=true`; R2 six-piece archive.
- A >= 2,481 hits; B >= 2,468 hits.
- No behavior supervision, no full-graph diffusion, no frozen `model/layers.py`
  or `model/model.py` changes.
