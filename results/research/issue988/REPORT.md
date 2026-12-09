# Issue #988 pre-run determinism gate

The issue was revised: the deterministic smoke is a **PRE-run, fail-closed
gate**. The earlier post-run draft was replaced; no post-run probe remains.

## Stage2

- `run_stage2_determinism_probe(tree_path, out_root, seed=42, epochs=10)`:
  two fresh 10-epoch runs, comparing `first_batch_sha`, `init_sha`,
  `epoch_loss_sha`, `sid_sha`.
- `stage2_determinism_gate(source, run_id, probe=None)` runs it on the frozen
  `run["source"]` under `results/research/issue988/gate/<run_id>/`.
- `stage2_worker_main` order: admission -> `freeze_run` -> **gate** -> training
  Popen. A failed gate writes `status: refused`, a receipt with
  `determinism_gate`, and returns **before** any training process exists. A
  passed gate is written to state and the completion receipt.
- `stage2_status` returns `determinism_gate` (also in the refused state).
- No post-run probe.

## Stage3

- `write_stage3_determinism_harness(sid, variant, out_root)` generates
  `run_stage3_det_probe_<variant>.py`: `NUM_EPOCHS=2`, `NO_EVAL=True`,
  `SKIP_TEST=True`, scratch `LOG_PATH`/`SAVE_PATH`, `GENREC_DETERMINISTIC=1`,
  `GENREC_SINGLE_GPU=1`, `GENREC_STAGE3_LAUNCHED=1`.
- `run_stage3_determinism_gate(harness, probe_root)` runs the harness twice and
  compares the ordered `(epoch, loss)` hash and the checkpoint tree hash.
- `stage3_start` computes the gate **before** `subprocess.Popen` of the formal
  trainer. `failed` -> `started: false`, `refused: "determinism gate failed"`,
  no training process. `passed` -> formal run starts; state/status carry
  `determinism_gate`.
- The detached post-run checker and `postrun_determinism` were removed.

## Tests

`tools/genrec-mcp/tests/test_determinism_gate.py` (5 tests):
gate PASS/FAIL with a mocked Stage2 probe; worker source order proves the gate
runs before the trainer Popen and the refusal path has no Popen; Stage3 harness
is 2-epoch/scratch; Stage3 gate passes on identical and fails on diverged fake
probes; `stage3_start` gates before Popen and status exposes it.

Together with `test_deterministic_mcp.py` and the determinism-core tests:
12 passed.

## Real smoke

- Stage2 gate on `TIGER_2018_base_rq_deterministic_calib_rq` (2x10 epoch):
  `passed`, all four hashes equal; wall 77.9 s cold / 6.2 s warm.
- Stage3 gate with the real 2-epoch harness on the finished base-RQ SID:
  `passed`, `epoch_loss_sha` and `checkpoint_sha` equal; 138 s for the pair
  (2x2 epoch, one card). Checkpoint binaries were deleted after recording their
  hashes (regenerable, not evidence).
- Results: `GATE_E2E.json`; gate probe outputs under
  `results/research/issue988/gate/`. No 1000-epoch Stage2, no 150-epoch Stage3, no
  Stage4/R2; no `model/*.py` change.
