# Issue #1048 — U4 CACI single-card accumulation

## Defect
The five U4 trainers were copied from `graphcoord/<m>_rq`, hardcoding
`gradient_accumulation_steps=1` and `global_batch = BATCH_SIZE_PER_RANK * world_size`.
On one card the effective global batch was 1024, violating #1047's 4096 protocol.

## Fix (wiring only)
- Local `GLOBAL_BATCH_SIZE = 4096`, `accumulation_steps()`, `optimizer_step_due()`.
- `accumulation`/`optimizer_steps` initialised before the config `print`/`_record`.
- `(total / accumulation).backward()`; step/zero/all-reduce/clip only at step boundaries;
  the final short group flushes.

No CACI/target/graph/model changes: `caci.py` stays `21a57c2cb27e6725b9c979b8a8ae054aea3034437c360cdfc949cb4e1cca9a46`, all five target
SHAs unchanged, `model/*.py` 20/20 identical.

## Verification
| check | result |
|---|---|
| tests | m3 56, ffl 51, wedge 51, m4 53, recip 50 passed |
| import | IMPORT_OK; `accumulation_steps(1)=4`, `(4)=1` |
| 1-step CPU/CUDA | 10 batches, 3 optimizer steps (4/8/10), accumulation 4, global 4096; CACI applied once (3 levels) |
| DDP/CUDA smoke | PASS all five |
| `model/*.py` | 20/20 zero diff |

No Stage2/SID/Stage3/Stage4, no training, no replay.
