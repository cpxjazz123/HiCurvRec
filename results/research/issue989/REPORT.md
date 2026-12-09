# Issue #989 MCP determinism gate acceptance

Short-run connectivity test of the #988 pre-run gate. No 1000-epoch Stage2, no
150-epoch Stage3, no Stage4/R2.

## Stage2 gate (real MCP call)

`mcp:stage2_determinism_phase_a TIGER_2018_base_rq_deterministic_calib_rq --seed 42 --epochs 10`

- status `passed`;
- `first_batch_sha`, `init_sha`, `epoch_loss_sha`, `sid_sha` all equal;
- 94.0 s cold / 6.0 s warm per 10-epoch run;
- evidence: `stage2_phase_a.json`.

## Stage3 gate (real 2x2-epoch)

`run_stage3_determinism_gate` with the generated
`run_stage3_det_probe_TIGER_2018_base_rq_singlecard_calib_rq.py` on the finished
base-RQ SID:

- status `passed`, both runs exit 0;
- `epoch_loss_sha` and `checkpoint_sha` equal;
- 438 s cold for the pair (2x2 epochs, one card); checkpoint binaries removed
  after hashing (regenerable);
- evidence: `stage3_gate.json`.

## Status visibility

Both live status calls return the `determinism_gate` key
(`stage2_status.json`, `stage3_status.json`). Its value is `null` for the legacy
runs because those runs predate the gate; the gate value is persisted only by a
gated launch (`stage2_worker_main` state/receipt, `write_stage3_determinism_gate`).
We did not fabricate a `passed` value into a legacy run's state or a variant's
launch-gate file.

## Negative control

`pytest tools/genrec-mcp/tests/test_determinism_gate.py -q` -> **7 passed**
(`gate_tests.log`). The tests assert: a failing gate refuses, the Stage2 worker
gate precedes the trainer Popen, the Stage3 gate precedes its Popen, and a
diverged probe pair yields `failed`.

## Boundaries

`GATE_TEST.json` records the commit, hashes, wall times and checks; no `model/*.py`
change and no formal training.
