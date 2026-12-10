# Issue #1041 verdict

PASS.

- Both helpers defined locally; `accumulation` initialised before config records.
- 1-step CPU/CUDA smokes reach exactly 3 optimizer steps for 10 batches with
  accumulation 4, flushing the tail group; global batch is 4096.
- Tests 56/51/51/53/50, DDP/CUDA smokes pass; `model/*.py` 20/20 zero diff;
  `calk.py` and target SHAs unchanged.
- #1040 remains OPEN and blocked until a new second-segment authorization locks the
  new SHA.
