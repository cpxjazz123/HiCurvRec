# v62 status reconciliation

## Corrected facts

1. **Stage2 orchestration receipt**: the framework's persisted
   `completion_receipt.json` says `world_size=4`; the actual run and metrics say
   `world_size=1`, `single_card=true`, `global_batch=4096` via `1024×4`
   gradient accumulation. The Stage2 metric/result evidence is authoritative;
   the completion receipt field is stale and must not be cited as a 4-rank run.
2. **Stage3 layer baseline**: `STAGE3_STATUS.json` had inherited L2/L3 deltas
   from v61 (`L2 2,645`, `L3 2,478`). The Phase-1 trace baseline is
   `L2 3,732`, `L3 2,788`; corrected deltas are `L2 -598`, `L3 -397`.
   `RESULT.json`, `REPORT.md`, and `VERDICT.md` already use this baseline.
3. **Export tool**: the anchor-aware rewrite tool SHA is
   `de17f784eae24c496b4701558be8053e8876f58c28a04ed3c26c7b387dd3b895`.
   It was used after the formal run with the existing checkpoint; no mechanism
   or `model/*.py` changed.
4. **KMeans**: the Stage2 trainer does not emit a `random_state` field in the
   persisted metrics; this is recorded as `NOT_AVAILABLE`, not fabricated.

## Boundaries

No retraining, Stage3 rerun, rerank, postprocess, Stage4/R2, replay, or
multi-seed run was performed for this reconciliation.
