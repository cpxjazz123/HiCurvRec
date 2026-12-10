Issue #1037 **PASS**; closing.

- Root causes: #1036's helper definitions were skipped by a `GLOBAL_BATCH_SIZE` guard, and `accumulation` was assigned after the config `_record`/print.
- All 5 trainers now define `accumulation_steps` / `optimizer_step_due` locally and initialise `accumulation` and `optimizer_steps` before the first config record; the loop divides by `accumulation`, steps only when `optimizer_step_due(...)` (last batch flushes), and records the actual optimizer step count.
- Unit tests: `accumulation_steps(1)=4`, `(4)=1`, indivisible global batch raises, step schedule 4/8/10 for 10 batches and 4/8 for 8.
- `import train_rqvae` IMPORT_OK for all five.
- 1-step smokes (600 synthetic items, micro 256, global 1024 → accumulation 4, 3 batches): CPU and single-GPU both reach exactly `optimizer_steps=1` via the tail flush (`smoke_*.txt`).
- Tests 55/50/50/52/49 passed (`pytest_*.txt`); DDP gloo 4-rank and CUDA smokes pass; 20/20 `model/*.py` byte-identical to Phase 1 (`model_zero_diff.json`).
- No Stage2/SID/Stage3/Stage4, no training, no replay. #1035 remains OPEN.
