# Issue #1037 — single-card gradient accumulation fix

## Defects found
1. The #1036 patch inserted `accumulation_steps()`/`optimizer_step_due()` calls but a
   guard (`if 'GLOBAL_BATCH_SIZE' not in s`) skipped the helper definitions, because
   those trainers already carried `GLOBAL_BATCH_SIZE` from the earlier phase copy.
   Result: `NameError` at `accumulation = accumulation_steps(world_size)`.
2. `accumulation = accumulation_steps(world_size)` sat after the config `print(...)`
   and `_record("train_start", ...)`, so `main()` raised
   `UnboundLocalError: local variable 'accumulation' referenced before assignment`.

## Fix (all 5 trainers, wiring only)
- Local module-level helpers:
  - `accumulation_steps(world_size)`: `(BATCH_SIZE_PER_RANK * world) | GLOBAL_BATCH_SIZE`,
    `ValueError` when not divisible; `accumulation_steps(1)=4`, `accumulation_steps(4)=1`.
  - `optimizer_step_due(step_index, num_batches, accumulation)`: true on every
    `accumulation`-th batch and on the final batch, so an incomplete tail group flushes.
- `accumulation = accumulation_steps(world_size)` and `optimizer_steps = 0` now precede
  the config `print` and `_record("train_start", ...)`.
- The loop keeps `(total / accumulation).backward()`; DDP all-reduce, grad clip,
  `optimizer.step()` and `zero_grad()` run only when `optimizer_step_due(...)`.
- `optimizer_steps` is recorded in `train_start` (as `gradient_accumulation_steps` and
  `global_batch_size`) and in each `train`/`train_end` event as the actual step count.

## Verification
| check | result |
|---|---|
| tests | m3 55, ffl 50, wedge 50, m4 52, recip 49 passed |
| `import train_rqvae` | IMPORT_OK, `accumulation_steps(1)=4`, `(4)=1` |
| 1-step CPU smoke | 600 items, micro 256, global 1024 -> accumulation 4, 3 batches, `optimizer_steps=1` (tail flush) |
| 1-step CUDA smoke | same, `optimizer_steps=1` |
| DDP gloo 4-rank | rc=0 all five |
| CUDA smoke | CUDA_SMOKE_OK all five |
| `model/*.py` | 20/20 byte-identical to Phase 1 (`model_zero_diff.json`) |

No training, no Stage2/SID/Stage3/Stage4, no replay. Smoke artifacts were written only
under `results/research/issue1037/` and removed after logging.
