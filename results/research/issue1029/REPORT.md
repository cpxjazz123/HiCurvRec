# Issue #1029 report (Phase 4 second segment, ordered with early stop)

Order: recip → m4 → wedge → ffl → m3, one run each, stop immediately on a
negative result. Locked implementation `dec5ea36a8`.

## Executed
Only **recip** was run.

| motif | hits@10 | Phase 1 | S_single | R@10 | R@5 | NDCG@10 | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| recip | 1,786 | 2,136 | 2,166 | 0.072098 | 0.060875 | 0.055743 | NEGATIVE |

`1,786 < 2,136`, so the protocol stopped the batch. m4, wedge, ffl and m3 were
**not** run.

## Protocol integrity
- Stage2 determinism gate PASS; Stage3 pre-run gate PASS.
- `test_final.json` has `stage3_count_only=true`, `predictions=null`, and no trace
  artifacts.
- Target: Phase 4 spectral split with calibrated gain `tk_gain=0.468278...`,
  `fallback_rows=0`, valid 2,052; `g=0` remains bitwise equal to Phase 1.
- SID `889b5e32fc1e0ac15f106bce5ecb06e7b6e4bd07294c8b36bb68b4665d0a5533`,
  L3 collision 0.041725, capacity guard OK.
- `model/*.py` zero diff; no mechanism/hyperparameter/protocol/eval change beyond
  the Phase 4 target plumbing recorded in #1025/#1027 and the entry-check digest
  fix.
- No repeat run, no multi-seed, no Stage4/R2/replay.

## Conclusion
The top-8 spectral split does not rescue recip: under the true calibrated v23 gain
it is 350 hits below Phase 1. Per the pre-registered rule the batch stops here;
the remaining four motifs are not evaluated.
