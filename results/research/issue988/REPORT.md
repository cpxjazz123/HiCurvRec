# Issue #988 post-run determinism smoke

## Implementation

### Stage2
- `run_stage2_determinism_probe(tree_path, out_root, seed=42, epochs=10)` is the
  low-level probe; `stage2_determinism_phase_a` wraps it.
- `stage2_postrun_determinism(source, run_id, complete)` runs the probe on the
  frozen run source under `results/research/issue987/postrun/<run_id>/`; a probe
  exception becomes `{status: failed, error: ...}` and never flips completion.
- `stage2_worker_main` calls it after the completion verdict and before writing
  `completion_receipt.json`; the receipt and state carry `postrun_determinism`.
- `stage2_status` returns `postrun_determinism` next to `completion_receipt`.

### Stage3
- `write_stage3_determinism_harness(sid, variant, out_root)` generates
  `run_stage3_det_probe_<variant>.py` under `results/research/_mcp_runtime/`:
  loads `train_HG-Rec.py`, sets `NUM_EPOCHS=2`, `NO_EVAL=True`, `SKIP_TEST=True`,
  `LOG_PATH`/`SAVE_PATH` to scratch, and exports `GENREC_DETERMINISTIC=1`,
  `GENREC_SINGLE_GPU=1`, `GENREC_STAGE3_LAUNCHED=1`.
- `stage3_start` spawns detached `tools/genrec-mcp/stage3_postrun_checker.py`:
  waits for the training PID, looks for a launch-scoped `test_final.json`, skips
  with a reason when absent, otherwise runs the harness twice with separate
  `GENREC_DET_PROBE_OUT`, compares `epoch_loss_sha` and `checkpoint_sha`, writes
  `results/stage3_T5Train/<variant>/postrun_determinism.json`.
- `stage3_status` returns the file as `postrun_determinism` (`pending` while
  live, `not_run` before the checker writes).

## Tests

`tools/genrec-mcp/tests/test_postrun_determinism.py` (5 tests) plus the #987
files:

```
tools/genrec-mcp/tests/test_postrun_determinism.py
tools/genrec-mcp/tests/test_deterministic_mcp.py
tools/research/determinism/tests
12 passed
```

Covered: mocked Stage2 probe attaches without changing completion and reports a
probe fault; the Stage3 harness is 2-epoch/scratch; status reads the JSON; the
checker passes on two identical fake probes and reports `skipped` without a
launch-scoped `test_final.json`.

## End-to-end smoke

- Stage2 (worker hook): the probe is invoked from `stage2_worker_main` on the
  frozen run source after the completion verdict; unit tests mock it and assert
  the receipt/state fields. A formal 1000-epoch run was not started (issue
  boundary), so the receipt path was verified structurally, not by a 1000-epoch
  replay.
- Stage2 (10-epoch gate): the #987 MCP tool ran two 10-epoch probes on
  `base_rq_deterministic_calib_rq`, `graphm4_geokernel_v32_rq`,
  `graphffl_geokernel_v40_rq`; all four hashes matched (see
  `results/research/issue987/PHASE_A_EVIDENCE.json`).
- Stage3: real 2-epoch probe harness run twice on the finished base-RQ SID
  (`sid = results/stage2_RQ-VAE/_runs/stage2_8e.../TIGER_2018_base_rq_singlecard_calib_rq/result/item_sids.json`),
  both exit 0 in 133 s total (~66 s/run, single card, 2 epochs). Comparison from
  `E2E_STAGE3.json`: `epoch_loss_sha` equal (`9b11d028...`) and `checkpoint_sha`
  equal (`840e2edf...`). The hash covers the ordered (epoch, loss) stream, not
  timestamps; the checkpoint hash covers every file under `ckpt/`.
  No 150-epoch run and no formal Stage2 run was started.

## Boundaries

No `model/*.py` change, no mechanism/hyperparameter/protocol/eval change, no
1000-epoch Stage2, no 150-epoch Stage3, no Stage4/R2.
