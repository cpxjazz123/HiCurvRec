# Stage 4 full audit (2026-12-02)

Command: `stage4_audit` over every generation discoverable under
`results/stage3_T5Train/`.

Report at the relaxed gate: `audits/audit_20261202T015248Z.json`

> **Gate correction (#455).** Commit `1212f639e` widened `archive_ready` and the
> uploader; `r2:genrec/189`, `190` and `191` were archived under that relaxed
> gate. The gate is restored: a missing metrics terminal event blocks
> `archive_ready`, a missing `decode_trace_manifest.json` is `FAIL`, and the
> uploader no longer accepts a log string as completion. These three archives
> remain historical diagnostics. They are **not** evidence for any curvature
> intervention and are not candidate acceptance.

| verdict | before repair | after repair |
|---|---:|---:|
| PASS | 0 | 3 |
| INCOMPLETE | 7 | 7 |
| FAIL | 341 | 338 |
| archive_ready (relaxed gate; now invalid) | 0 | 3 |
| scanned | 348 | 348 |

Most frequent remaining findings:

| check | count |
|---|---|
| `test_final_key` (old generations missing the current Stage2/Stage3 identity keys) | 3161 |
| `trace_manifest` missing (WARN at `1212f639`; now `FAIL`) | 337 |
| `stage3_config_batch_size` != 1024 | 316 |
| `decode_trace.npz` missing | 257 |
| `stage3_config_num_epochs` / `stage3_completed_epochs` != 150 | 228 |
| `archive_binding` missing | 225 |
| `stage3_run_id` disagrees | 225 |
| `stage2_export_manifest` missing | 225 |
| `sid_sha256` missing/mismatch | 221 |
| `predictions` missing | 194 |

## Repairs applied

1. **Prediction/trace SID namespace.**  Predictions and trace shards deliberately
   carry model tokens (`raw SID + 1`, RecBole/TIGER namespace).  The merge and
   Stage4 audit now compare them against `SID mapping + 1` instead of raw SID.
   This removed the `prediction_sid` failure class (147 runs) without rewriting
   any archived prediction rows.
2. **Trace merge.**  Re-ran `merge_existing_trace.py` for the three newest runs;
   all produced `decode_trace.npz` with `rank_mismatches=0`:
   - `graphpos`  r10=0.0974487324, sha256 `5e98ba77...`
   - `graphprune` r10=0.1009203940, sha256 `a3ec57e9...`
   - `graphlow2` r10=0.0989019861, sha256 `79056541...`
3. **Metrics terminal event.**  `train_HG-Rec.py` now writes `test` and
   `train_end` before the trace merge, so a merge failure cannot erase the
   completion record.  The uploader requires the metrics stream's own terminal
   event; the removed log-text fallback is not completion evidence.
4. **Archive.**  The three repaired runs were uploaded under the relaxed gate:
   `r2:genrec/189/` (graphpos), `190/` (graphprune), `191/` (graphlow2).  Their
   ledger entries now carry `gate_annotation`; do not treat them as accepted.

## Remaining failure classes

- 338 FAIL are dominated by legacy generations that predate the current
  `test_final.json` provenance schema (missing `stage3_checkpoint_sha256`,
  `archive_binding`, Stage2 hashes, `stage3_run_id`, predictions, etc.).  These
  cannot be made PASS by code; they need explicit legacy classification or a
  replay/backfill decision.
- 257 generations still lack `decode_trace.npz`.
- `quasid2` has an older merged trace without `target_sid`; it remains FAIL.
