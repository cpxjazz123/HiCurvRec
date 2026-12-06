# Stage3 clean-MCP archive contract fix (Issue #746 follow-up)

## Root causes
1. Commit `1c8d6e2e6` overwrote `stage3_T5Train/{train_HG-Rec,sid_beam_search}.py` with a pre-#469 version: per-rank batch 4096 (audit expects 1024), no in-test trace, no `stage3_checkpoint_sha256`, and no barrier between rank-0 checkpoint write and test checkpoint load.
2. The missing barrier allowed ranks 1–3 to load an older checkpoint while rank 0 saved the final best. Replaying the final checkpoint matched rank 0 exactly (0 mismatches) and differed on ranks 1–3 (9/12/14 in the first 1,024 rows).
3. `decode_trace.py` beam semantics were not at fault: `sid_beam_search` and `traced_search` produced identical tokens on the same batch.

## Fix
Restored the production Stage3 trainer and SID beam tracer from `1c8d6e2e6^`:
- `BATCH_SIZE = 1024` (global 4096 on four ranks), matching the Stage4 manifest contract.
- `RECORD_DECODE_TRACE = True`: same-run shards, identity receipts, merged `decode_trace.npz`, table and `decode_trace_manifest.json`.
- `dist.barrier()` before every rank loads the test checkpoint.
- `stage3_checkpoint_sha256` written into `test_final.json`.

## Verification
- `stage3_T5Train/tests`, issue #420 identity tests, issue #139 shard test, Stage4 tests: **32 passed**.
- One-batch production `evaluate` with a real v3 checkpoint: trace NPZ contains 32 arrays × 64 rows and the prediction dump has 64 lines.
- Regression test asserts the barrier precedes `load_state_dict` and the checkpoint SHA field is wired.
