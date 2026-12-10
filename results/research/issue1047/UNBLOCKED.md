# #1047 unblocked by #1048

#1048 (commit `9c0ac3d0c6`) added the single-card accumulation helpers to all five U4
trainers: `GLOBAL_BATCH_SIZE=4096`, `accumulation_steps(1)=4`, tail flush and
`optimizer_steps` in the records. 1-step CPU/CUDA reach 3 optimizer steps at 4/8/10 with
CACI applied; tests 56/51/51/53/50 and DDP/CUDA smokes pass; `caci.py`
(21a57c2c…) and all five target SHAs unchanged.

#1047's code lock `990f6ee629` no longer matches the trainers. Per its boundary a
re-issued second-segment authorization must lock `9c0ac3d0c6`; the CACI gate already
passed (0.971-0.993).
