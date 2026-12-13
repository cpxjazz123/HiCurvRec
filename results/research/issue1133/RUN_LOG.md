# Issue #1133 run log

- `INFRA_MODE=FROZEN`; one authorized v55 single-card Stage2/Stage3 pilot.
- Preflight PASS: target SHA/digest/identity, graph, model 4/4, codebook 256,
  valid 2,052, rank 32, 235 components, P0 errors.
- Stage2: 1000 epochs, single card, micro 1024 x accumulation 4 = global 4096.
- Stage3: single GPU, 150 epochs, COUNT_ONLY; no Stage4/R2/replay/multi-seed.
- Stage2 completed: collision `0.0422294`, occupancy L1 253/193, L2 255/245, L3 256/105.
- Stage3 completed 150 epochs COUNT_ONLY: full `1,769`, L1 `10,342`, recall@10 `0.071411`.
- Stage2 unchanged after Stage3 (manifest diff exit 0).
