# #1040 blocker: U2 CALK trainers do not implement single-card accumulation

The five `TIGER_2018_graph<m>_geokernel_u2_calk_rq` trainers were copied from
`graphcoord/<m>_rq`, which hardcodes `gradient_accumulation_steps=1` and
`global_batch = BATCH_SIZE_PER_RANK * world_size`. On the one visible card the
effective global batch is therefore **1024**, not the 4096 required by #1040.

Evidence (same in all five trees):
- `train_rqvae.py`: `accumulation_steps=1 global_batch={BATCH_SIZE_PER_RANK*world_size}`
- no `GLOBAL_BATCH_SIZE`, no `accumulation_steps()` / `optimizer_step_due()`.

No Stage2/SID/Stage3 was started; no checkpoint or SID exists for the CALK arms.
Per the issue boundary ("若必须改,停止并新建修复 Issue"), this needs a dedicated
first-segment fix issue before #1040 can run.
