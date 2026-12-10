Issue #1041 **PASS**; closing.

- Root cause: the U2 trainers were copied from `graphcoord/<m>_rq` and lacked `GLOBAL_BATCH_SIZE`, `accumulation_steps`, `optimizer_step_due`; single-card global batch was 1024.
- All five now define the helpers locally, initialise `accumulation`/`optimizer_steps` before the config records, divide by accumulation, step only when due, and flush the tail group.
- `accumulation_steps(1)=4`, `(4)=1`; indivisible global batch raises; schedule 4/8/10 on 10 batches.
- 1-step CPU/CUDA (real data, 9922/1024 = 10 batches): 3 optimizer steps at 4/8/10, accumulation 4, global 4096; weighted CALK loss active.
- Tests 56/51/51/53/50 passed; DDP gloo 4-rank and CUDA smokes PASS; `model/*.py` 20/20 zero diff; `calk.py` `fe235ab8…` and all five target SHAs unchanged.
- No Stage2/SID/Stage3/Stage4, no training, no replay.
- #1040 stays OPEN; a new authorization must lock the new SHA after white-box review.
