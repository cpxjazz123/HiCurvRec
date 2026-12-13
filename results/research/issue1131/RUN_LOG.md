# Issue #1131 run log

- `INFRA_MODE=FROZEN`; one authorized v54 single-card Stage2/Stage3 pilot.
- First preflight used `forward.npz` for the graph SHA and failed (hash mismatch);
  switched to the canonical `undirected.npz` (`21307d05...`), no code/target change.
- Preflight PASS: target SHA/digest/identity, graph, model 4/4, codebook 256,
  valid 2,052, rank 32, 235 components, P0 errors.
- Stage2: 1000 epochs, single card, micro 1024 x accumulation 4 = global 4096.
- Stage3: single GPU, 150 epochs, COUNT_ONLY; no Stage4/R2/replay/multi-seed.
- Stage2 completed: collision `0.0420278`, occupancy L1 253/141, L2 256/258, L3 256/130.
- Stage3 completed 150 epochs COUNT_ONLY: full `2,013`, L1 `10,605`, recall@10 `0.081261`.
- Stage2 unchanged after Stage3 (manifest diff exit 0).
