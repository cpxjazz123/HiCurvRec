# #1040 unblocked by #1041

#1041 (commit `9d13c79cca`) added the single-card accumulation helpers to all five
U2 trainers: `GLOBAL_BATCH_SIZE=4096`, `accumulation_steps(1)=4`, tail flush, and
`optimizer_steps` in the records. 1-step CPU/CUDA smokes reach 3 optimizer steps at
batches 4/8/10; tests 56/51/51/53/50 and DDP/CUDA smokes pass; `calk.py` and target
SHAs unchanged.

#1040's code lock `119017ab62` no longer matches the trainers. Per its boundary this
requires a re-issued second-segment authorization locking `9d13c79cca`; no training
was started here.
