# Issue #1041 — U2 CALK single-card accumulation

## Defect
The five U2 trainers were copied from `graphcoord/<m>_rq`, which hardcodes
`gradient_accumulation_steps=1` and `global_batch = BATCH_SIZE_PER_RANK * world_size`.
On one card the effective global batch was 1024, violating #1040's 4096 protocol.

## Fix (wiring only)
- Local `GLOBAL_BATCH_SIZE = 4096`, `accumulation_steps()`, `optimizer_step_due()`.
- `accumulation = accumulation_steps(world_size)` and `optimizer_steps = 0` before the
  config `print`/`_record("train_start")`; records now carry the real accumulation,
  global batch and optimizer step count.
- `(total / accumulation).backward()`; DDP all-reduce, clip, `optimizer.step()` and
  `zero_grad()` only when `optimizer_step_due(...)`; the final short group flushes.

No CALK/target/graph/model change: `calk.py` still `fe235ab8…` in all five, target SHAs
match issue #1040's table, `model/*.py` 20/20 identical.

## Verification
| check | result |
|---|---|
| tests | m3 56, ffl 51, wedge 51, m4 53, recip 50 passed |
| import | IMPORT_OK; `accumulation_steps(1)=4`, `(4)=1` |
| 1-step CPU/CUDA | 10 weighted calls, 3 optimizer steps (4/8/10), accumulation 4, global 4096 |
| DDP gloo / CUDA smoke | PASS all five |
| `model/*.py` | 20/20 zero diff |

No Stage2/SID/Stage3/Stage4, no training, no replay.
