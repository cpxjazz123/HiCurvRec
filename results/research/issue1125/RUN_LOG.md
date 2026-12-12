# Issue #1125 run log

- Issue #1125: one authorized recip v51b single-card Stage2/Stage3 pilot.
- `INFRA_MODE=FROZEN`; no public Infra/assets/entry modifications.
- Training is required: acceptance uses new Stage3 `test_final.layer_hits`.
- Pre-run gate `PREFLIGHT.json`: PASS (target SHA/digest, identity, graph SHA,
  model 4/4, codebook 256, rank 32, valid 2,052, P0 errors).
- Stage2 must be one complete 1000-epoch run; graph loss is intentionally 0
  before the frozen epoch-500 ramp, so no early stop.
- Stage3: single GPU, 150 epochs, COUNT_ONLY; no Stage4/R2/replay/multi-seed.
