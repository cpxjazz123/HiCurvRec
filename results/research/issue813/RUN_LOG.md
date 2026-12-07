# Issue #813 Run Log

- 2026-12-07: read issue #813; fixed ARM `TIGER_2018_hidvae_rq`, issue commit `356d0074ad`, current runnable commit `f9036ad40d` (model package + provenance docstrings only; source digest `bbe8e7a6…`).
- 2026-12-07: alignment evidence `ALIGNED` at `f9036ad40d` (9/9); `audit_ten.py` 20/20 ALIGNED.
- 2026-12-07: `stage2_start` dispatched run `stage2_fd54b4aa0f7a4119a50eb5efd0c2e0c2`; single visible A100-40GB -> world_size=1, per-rank/total batch 4096.
- 2026-12-07: admission smoke passed (`entry`; grader reported levels 256/255/256, collision 0.036888 on the 1-epoch smoke).
- 2026-12-07: training observations (1000-epoch run in progress): codebook loss rose early then declined; evaluated three-code collision 0.9715@50, 0.9532@100, 0.9315@150, 0.9106@200, 0.8930@250, 0.8761@300, 0.8502@350. This is a genuine collapse/out-of-gate trajectory; Stage3 will need the documented waiver if the final SID stays >=0.40.
