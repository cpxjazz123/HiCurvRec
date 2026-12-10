# #1044 unblocked by #1045

#1045 (commit `88bafb6df0`) added the single-card accumulation helpers to all five U3
trainers: `GLOBAL_BATCH_SIZE=4096`, `accumulation_steps(1)=4`, tail flush and
`optimizer_steps` in the records. 1-step CPU/CUDA reach 3 optimizer steps at batches
4/8/10; tests 57/52/52/54/51 and DDP/CUDA smokes pass; `trcbt.py` (67d1b312…) and all
five target SHAs unchanged.

#1044's code lock `f885307d2b` no longer matches the trainers. Per its boundary a
re-issued second-segment authorization must lock `88bafb6df0`; no training was started.
