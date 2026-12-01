# Issue #418 - identity and target validation for merge-only trace

- `results/research/issue415/merge_existing_trace.py` now requires
  `decode_trace_manifest.json` binding run_id/generation, SID SHA, checkpoint SHA, shard SHAs
  and frozen protocol: world4, 1024/rank, accumulation1, global4096, 150 epochs, seed42, beam20.
- Cross-checks: test_final run/config/world/epochs, actual `HG_Rec.log` completion, complete
  unique global_row set (0..n_eval-1), trace/predictions row alignment, target_item and
  target_sid against item_sids, hit vs target_rank, per-row checkpoint SHA, SID SHA, merged
  recall vs test_final.
- All parse/IO/missing-field failures write `merge_receipt.json` with status failed.
- Synthetic tests: valid merge; duplicate rows; rank mismatch; mixed checkpoint (3 passed).
- Bridge #414 still has no shards and fails with a receipt; its 0.0931697 remains a repository
  report, not a same-run archived result. Graphclin's old shards likewise lack identity.
- No model load, decode, replay, retrain, seed or test rerun.
