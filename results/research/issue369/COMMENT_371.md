Fixed in `ad0bfd903`.

- `sid_beam_search(..., target_tokens=...)` records L1/L2/L3 rank, beam and survival inside the **actual test beam**.
- `evaluate` writes `decode_trace_shards/rank<r>.npz` on every rank.
- `decode_trace.write_trace_from_shards` merges by `global_row`, checks the same predictions row/rank-for-row/rank, and writes `decode_trace.npz`; `record_with_model` (the separate second decode) is removed.
- Final generation `Dec-01-2026_14-02-05`: 24,772 rows, **0 rank mismatches**, trace captured in the test; identity binds `sid_sha256=8f66adfa...` and the checkpoint sha256.
