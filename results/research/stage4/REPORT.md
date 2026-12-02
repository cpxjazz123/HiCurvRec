# Stage 4 full audit (2026-12-02)

Command: `stage4_audit` over every generation discoverable under
`results/stage3_T5Train/`.

Report: `audits/audit_20261202T013620Z.json`

| verdict | count |
|---|---|
| PASS | 0 |
| INCOMPLETE | 7 |
| FAIL | 341 |
| archive_ready | 0 |
| scanned | 348 |

Most frequent findings:

| check | count |
|---|---|
| `test_final_key` (old generations missing the current Stage2/Stage3 identity keys) | 3161 |
| `trace_manifest` missing | 337 |
| `stage3_config_batch_size` != 1024 | 316 |
| `decode_trace.npz` missing | 260 |
| `stage3_config_num_epochs` / `stage3_completed_epochs` != 150 | 228 |
| `archive_binding` missing | 226 |
| `stage3_run_id` disagrees | 225 |
| `stage2_export_manifest` missing | 225 |
| `sid_sha256` missing/mismatch | 222 |
| `predictions` missing | 194 |
| `prediction_sid` disagrees with the SID mapping | 147 |

Systemic finding on the three newest arms:

- `graphpos` (`Dec-02-2026_11-35-11`), `graphprune`
  (`Dec-02-2026_11-51-03`) and `graphlow2` (`Dec-02-2026_12-18-39`) wrote
  per-rank trace shards and a manifest, but the merge refused with
  `prediction target/target_sid disagrees with SID mapping`.
- In all three, each prediction `target_sid` code is exactly `SID mapping + 1`
  (for example `[145, 4, 211, 769]` vs `[144, 3, 210, 768]`). The merge contract
  compares exact equality, so no `decode_trace.npz` is produced.
- `quasid2` (`Dec-02-2026_02-44-49`) has a merged `decode_trace.npz` from an
  earlier replay, but it lacks `target_sid` and still fails `prediction_sid`.

Conclusion: Stage4 currently reports no generation as archive-ready. The first
repair target is the prediction `target_sid` offset (or the merge/audit contract,
if `+1` is the intended tokenization convention); the second is the missing
`train_end` event in `training_metrics.jsonl`, which keeps `archive_ready` false
even when the trace itself is coherent.
