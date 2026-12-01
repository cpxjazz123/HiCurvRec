# Issue #423 - restore production trace path after #421 regression

- Restored `stage3_T5Train/train_HG-Rec.py` from ab62cea production path, then reapplied only
  the #421 changes: BATCH_SIZE=1024, RECORD_DECODE_TRACE, same-run trace/target_sid,
  shared checkpoint load, prediction builder, rank identity + manifest, merge-only entry.
- Identity and manifest are built by `stage3_T5Train/trace_identity.py` functions used by the
  trainer: shared generation, local batch 1024, accumulation 1, global 4096.
- `validate_frozen_batch` is called before training and rejects wrong four-rank batch.
- `trace_manifest` used by rank0; merge entry called as subprocess (no replay).
- Tests: identity rank1, manifest batch fields, bad-config rejection, trainer wiring source
  references; merge tests (valid/duplicate/rank/mixed checkpoint). No model decode/retrain/test.
- #414 evidence gap still stands; no historical beam reconstructed.
