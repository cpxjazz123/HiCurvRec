# Issue #1135 run log

- `INFRA_MODE=FROZEN`; one authorized v56 single-card Stage2/Stage3 pilot.
- Preflight PASS: target SHA/digest/identity, graph, model 4/4, codebook 256,
  valid 2,052, rank 32, 235 components, t=e^-1, mean|Fhat|=1.
- Stage2: 1000 epochs, single card, micro 1024 x accumulation 4 = global 4096.
- Stage3: single GPU, 150 epochs, COUNT_ONLY; no Stage4/R2/replay/multi-seed.
