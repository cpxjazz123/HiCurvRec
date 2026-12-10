Issue #1045 **PASS**; closing.

- Root cause: U3 trainers copied from `graphcoord/<m>_rq` lacked `GLOBAL_BATCH_SIZE`, `accumulation_steps`, `optimizer_step_due`; single-card global batch was 1024.
- All five now define the helpers locally, initialise `accumulation`/`optimizer_steps` before the config records, divide by accumulation, step only when due, and flush the tail group.
- `accumulation_steps(1)=4`, `(4)=1`; indivisible global batch raises.
- 1-step CPU/CUDA (9,922 items / 1024 = 10 batches): 3 optimizer steps at 4/8/10, accumulation 4, global 4096, TR-CBT target loaded, graph loss > 0.
- Tests 57/52/52/54/51 passed; DDP gloo 4-rank and CUDA smokes PASS; `model/*.py` 20/20 zero diff; `trcbt.py` `67d1b312…` and all five target SHAs unchanged.
- No Stage2/SID/Stage3/Stage4, no training, no replay. #1044 stays OPEN for re-issuance.
