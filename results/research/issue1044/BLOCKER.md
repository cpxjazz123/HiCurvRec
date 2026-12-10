# #1044 blocker: U3 TR-CBT trainers lack single-card accumulation

The five `TIGER_2018_graph<m>_geokernel_u3_trcbt_rq` trainers were copied from
`graphcoord/<m>_rq` and hardcode `gradient_accumulation_steps=1`,
`global_batch = BATCH_SIZE_PER_RANK * world_size`. On the one visible card the
effective global batch is **1024**, not the 4096 required by #1044.

Evidence (all five): no `GLOBAL_BATCH_SIZE`, no `accumulation_steps()` /
`optimizer_step_due()`; the config record prints `accumulation_steps=1`.

Target SHAs and `trcbt.py` SHA `67d1b312…` match the issue table; no Stage2/SID/Stage3
was started. Per the boundary ("若必须改,停止并新建修复 Issue"), this needs a dedicated
first-segment fix issue before #1044 can run.
