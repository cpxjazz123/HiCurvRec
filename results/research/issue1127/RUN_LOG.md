# Issue #1127 run log

- Issue #1127: one authorized recip v52 single-card Stage2/Stage3 pilot.
- `INFRA_MODE=FROZEN`; no public Infra/assets/entry changes.
- Pre-run gate `PREFLIGHT.json`: PASS (target SHA/digest, identity, graph SHA,
  model 4/4, codebook 256, valid 2,052, beta rows 1,563, P0 errors).
- Stage2: one complete 1000-epoch single-card run; graph ramp is 501-1000.
- Stage3: single GPU, 150 epochs, COUNT_ONLY; no Stage4/R2/replay/multi-seed.
- No tuning of beta/t/top-k/gain/layer weights.

## Completion

- Stage3 finished 150/150, COUNT_ONLY; full 1,957, L1 10,024, recall@10 0.0790005.
- Stage2 manifest after Stage3: exit 0; `changed=0`.
- No Stage4/R2/replay/multi-seed/tuning.
- final verdict: NEGATIVE.
