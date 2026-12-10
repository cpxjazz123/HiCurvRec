# Issue #1045 — U3 single-card accumulation

## Defect
The five U3 trainers were copied from `graphcoord/<m>_rq`, which hardcodes
`gradient_accumulation_steps=1` and `global_batch = BATCH_SIZE_PER_RANK * world_size`.
On one card the effective global batch was 1024, violating #1044's 4096 protocol.

## Fix (wiring only)
- Local `GLOBAL_BATCH_SIZE = 4096`, `accumulation_steps()`, `optimizer_step_due()`.
- `accumulation`/`optimizer_steps` initialised before the config `print` and
  `_record("train_start")`; records carry real accumulation, global batch and step count.
- `(total / accumulation).backward()`; all-reduce/clip/step/zero only at step boundaries;
  the final short group flushes.

No TR-CBT/target/graph/model changes: `trcbt.py` stays `67d1b31229903328c6a1c59533c856ac8f00bda292d8f109c55b40c8bf318256`, all five
target SHAs match #1044, `model/*.py` 20/20 identical.

## Verification
| check | result |
|---|---|
| tests | m3 57, ffl 52, wedge 52, m4 54, recip 51 passed |
| import | IMPORT_OK; `accumulation_steps(1)=4`, `(4)=1` |
| 1-step CPU/CUDA | 10 batches, 3 optimizer steps (4/8/10), accumulation 4, global 4096, graph loss > 0 |
| DDP gloo / CUDA smoke | PASS all five |
| `model/*.py` | 20/20 zero diff |

No Stage2/SID/Stage3/Stage4, no training, no replay.
