Issue #1048 **PASS**; closing.

- Root cause: U4 trainers copied from `graphcoord/<m>_rq` lacked `GLOBAL_BATCH_SIZE`, `accumulation_steps`, `optimizer_step_due`; single-card global batch was 1024.
- All five now define the helpers, initialise `accumulation`/`optimizer_steps` before config records, divide by accumulation, step only when due, and flush the tail group.
- `accumulation_steps(1)=4`, `(4)=1`; indivisible global batch raises.
- 1-step CPU/CUDA (9,892 train items / 1024 = 10 batches): 3 optimizer steps at 4/8/10, accumulation 4, global 4096; CACI applied once with 3 levels, non-degenerate; loss finite.
- Tests 56/51/51/53/50 passed; DDP gloo 4-rank and CUDA smokes PASS; `model/*.py` 20/20 zero diff; `caci.py` `21a57c2c…` and all five target SHAs unchanged.
- No Stage2/SID/Stage3/Stage4, no training, no replay. #1047 stays OPEN for re-issuance.
