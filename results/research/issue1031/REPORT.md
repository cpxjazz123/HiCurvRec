# Issue #1031 report (Phase 5 second segment, ordered with early stop)

Order: recip → m4 → wedge → ffl → m3, one run each, stop immediately on a
negative result. Locked implementation `c8b1b8a7a5`.

## Executed
Only **recip** was run.

| motif | hits@10 | Phase 1 | S_single | R@10 | R@5 | NDCG@10 | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| recip | 1,742 | 2,136 | 2,166 | 0.070321 | 0.059906 | 0.055133 | NEGATIVE |

`1,742 < 2,136`, so the batch stopped. m4, wedge, ffl and m3 were **not** run.

## Mechanism context
recip protects 30 near-degenerate directions (92.29% of the spectral energy) and
applies the kernel to only two separated directions. A result close to Phase 1
would have meant the mechanism's room to act is too small; instead the result is
394 hits **below** Phase 1, the worst of the three recip attempts (Phase 3 1,802,
Phase 4 1,786, Phase 5 1,742).

Phase 5 therefore does not rescue recip; per the pre-registered rule this issue
records the negative and closes without running the remaining motifs.

## Protocol integrity
- Stage2 determinism gate PASS; Stage3 pre-run gate PASS.
- `test_final.json`: `stage3_count_only=true`, `predictions=null`, no trace artifacts.
- SID `b71918fb…`, L3 collision 0.044850, capacity guard OK (`l1_norm` 0.0156).
- `model/*.py` zero diff; no mechanism/hyperparameter/protocol/eval change.
- No repeat run, no multi-seed, no Stage4/R2/replay.
