# Issue #990: Stage3 COUNT_ONLY test mode

`GENREC_COUNT_ONLY=1` keeps the beam-search metrics and accumulates four integer
layer counts; it disables predictions, per-beam shards, the trace merge, the
derived table and the manifest. Default path is unchanged.

## Implementation

- `COUNT_ONLY = os.environ.get("GENREC_COUNT_ONLY") == "1"` (module constant,
  default false). When true it forces `SID_PREDICTION_DUMP=False` and
  `RECORD_DECODE_TRACE=False`.
- `evaluate()` raises if COUNT_ONLY is combined with a missing SID beam search
  (fail-closed) and otherwise adds, per batch, `L1/L2/L3_survived.sum()` and
  `hit.sum()` into integer counters. No `_trace_rows`, no `np.savez`.
- Shards carry `layer_hits` (four ints); rank 0 sums them on the existing
  metric-reduction path and writes `layer_hits` into `test_final.json` together
  with `stage3_count_only: true`.
- `layer_hit_summary()` derives `L*_first_loss` and `L2_given_L1`/`L3_given_L2`
  (null on a zero denominator).
- The merge/manifest block stays gated on `RECORD_DECODE_TRACE`, so COUNT_ONLY
  never runs `merge_existing_trace.py`/`decode_trace.py`; no replay.

## Real diagnostic (existing SID + checkpoint, no training)

`count_only_runner.py`: `NUM_EPOCHS=0`, `TEST_ONLY_CKPT=.../HG_Rec_best.pth`
(SID `900f98ce...`, checkpoint `704c4d96...`), single card.

- wall: **36.2 s** for the whole test-only process;
- metrics identical to the archived full run: R@10 `0.07270305183271436`,
  NDCG@10 `0.055954658804739515`, n_eval 24,772;
- `test_final.json.layer_hits`:
  `L1=10094`, `L2=2856`, `L3=2306`, `full=1801`,
  `L1_first_loss=14678`, `L2_first_loss=21916`, `L3_first_loss=22466`,
  `L2|L1=0.282940...`, `L3|L2=0.807423...`;
- artifacts check: no `decode_trace_shards/`, `decode_trace.npz`,
  `decode_trace_table.csv`, `decode_trace_manifest.json`, `predictions/`.

## Cross-check against an existing full trace

`cross_check.py` reads `Dec-09-2026_17-33-51/decode_trace.npz` (same SID and
checkpoint) and sums `L*_survived`/`hit` over its 24,772 rows:

| count | trace | COUNT_ONLY |
|---|---|---|
| L1 | 10094 | 10094 |
| L2 | 2856 | 2856 |
| L3 | 2306 | 2306 |
| full | 1801 | 1801 |

All four equal (`CROSS_CHECK.json`).

## Time saved vs the full R2 path

In the archived full generation `17-33-51`, `test_final.json` was written at
17:57:04 and the derived `decode_trace_table.csv` at 18:00:23 — **199 s** of
merge/table post-processing after the test, in addition to the predictions JSONL
written during the test (issue estimate: 5-8 min). COUNT_ONLY has none of it:
post-processing is zero and the whole test-only process is 36.2 s.

## Tests

- `stage3_T5Train/tests/test_count_only.py`: **2 passed** - COUNT_ONLY disables
  trace/predictions and `layer_hit_summary` math incl. null ratios; the default
  environment keeps `SID_PREDICTION_DUMP=True`/`RECORD_DECODE_TRACE=True`.
- Protected suite (§101): **37 passed in 30.95 s**
  (`stage3_T5Train/tests`, `results/research/issue420/tests`,
  `results/research/issue139/test_decode_trace_shards.py`, `tools/stage4/tests`);
  log in `protected_suite.log`.

## Boundaries

No model/beam/epochs/protocol change; `model/*.py` zero diff; no 150-epoch run,
no R2, no Stage4, no replay.
