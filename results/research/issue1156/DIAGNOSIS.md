# Issue #1156 diagnosis

## What happened

Stage2 export is byte-consistent with the frozen Phase-1 L1: `frozen_l1.items=9,922`,
`l1_mismatches=0`, `stage2_changed=0`; phase1 SID `221404d6...`, run SID `4df7bdb1...`.

Stage3 trained 150 epochs on the new SID and wrote `test_final.json` with
`stage3_count_only=true`; `sid_sha256=4df7bdb1...`. Its `layer_hits` are:

| layer | new | Phase 1 | delta |
|---|---:|---:|---:|
| L1 | 10,410 | 11,604 | -1,194 |
| L2 | 2,982 | 3,732 | -750 |
| L3 | 2,375 | 2,788 | -413 |
| full | 1,857 | 2,136 | -279 |

`L2|L1=0.286455` vs `0.321613`; `L3|L2=0.796445` vs `0.747053`.

## Root-cause classification

- **H1 export rewrote L1**: refuted. `ExportRQVAE` adapter + `VX.assert_frozen_l1`
  passed with 0/9,922 mismatch; manifest `stage2_changed=0`.
- **H2 Stage3 model drift under the new SID**: supported. The final Stage3 L1
  prediction count is a model-behaviour statistic, not a byte identity check; the
  new SID has a larger fourth-token vocabulary (790 vs 781) and changed L2/L3
  training targets, so L1 beam survival can move even with frozen L1 targets.
- **H3 collapse**: refuted. Last Stage2 `collapse_ratio=0.962086 >= 0.7`.
- **H4 pure-query half-split**: `COUNT_ONLY` writes no per-query predictions;
  half-split is `NOT_AVAILABLE_COUNT_ONLY`/`ATTRIBUTION_UNDERPOWERED`; only the
  merged gate is available.

## Gate

Gate 1 applies because `L1=10,410 != 11,604`; label
`INVALID_PREFIX_COUNT_FREEZE` (not a valid negative). `full=1,857 <= 2,136`
also fails the positive gate. No second run, no Stage4/R2.
