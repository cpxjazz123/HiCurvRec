# Issue #415 - merge-existing-only decode-trace archive entry

- Entry: `results/research/issue415/merge_existing_trace.py`.
  It imports `write_trace_from_shards` and calls it directly; it never loads a model, calls
  generate/traced_search/main, or reruns test.
- Validations: exactly rank0..rank3 trace shards; no duplicate global_row inside/across shards;
  predictions count/rows align; SID sha256 matches `test_final`; checkpoint exists and every
  prediction row carries the same checkpoint SHA; merged recall equals `test_final`.
- Failure receipts: `merge_receipt.json` with status=failed and the concrete error.
- Synthetic tests: valid merge, duplicate row rejection, rank mismatch rejection, mixed
  checkpoint rejection (3 passed).
- Real offline merge (copy of graphclin generation): 24,772 rows, R@10 0.10314064266106895,
  0 rank mismatches; no model decode.
- #414 bridge generation has no `decode_trace_shards`; entry produced a failure receipt and the
  evidence gap remains.
