Fixed in `ad0bfd903fc9aab1dfd54696dd8d118ddabcc29c` (pushed; local/remote main same SHA).

The rank-0-only `dist.barrier()` at the trace-finalization site was removed. The four trace shards are already durable before `test_final.json`; rank 0 merges them without a collective, then writes `train_end` and `test_done`. The deadlocked generation `Dec-01-2026_13-45-00` is retained as a failed/invalid generation and was not archived.

Verified on the rerun `Dec-01-2026_14-02-05`:
- `decode_trace.npz` written, 24,772 rows, **0 rank mismatches**, identity binds SID `8f66adfa...` and the checkpoint sha256;
- `test_final.json` and `train_end` present, all ranks exited;
- R2 archive 159 contains the five pieces.
