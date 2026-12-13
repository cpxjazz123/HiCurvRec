# Issue #1143 report - v59b exact pair-swap pre-check

## Result

**PREFIX_CHANNEL_CLOSED.** One offline pre-check, no training.

| item | value |
|---|---:|
| fit / eval items | 1,026 / 1,026 |
| graph edges / nodes | 3,578 / 2,052 |
| `eta` | 0.0236572420 |
| observed cut | 946.880647 -> 953.715148 |
| cut reduction | **-0.00721791095** |
| reassigned | 150 / 1,026 = **0.1461988304** |
| global control max | 0.00386654 |
| degree control max | -0.00355738 |
| advantage | **-0.01108445** |
| pooled p | **0.726062** |
| Jaccard global / degree | 1.000000 / 1.000000 |

Gate outcomes: reassignment out of window, negative advantage, p > 0.05,
degree Jaccard > 0.80. All four fail; no branch to a real run.

## M1/M2

- M1 removed: exact one-pass pair swap, each item at most once, no capacity,
  no ICM/multi-sweep. `passes=1` recorded.
- M2 removed: KMeans centers fitted on fit-only encoder latents; eval split is
  disjoint. Phase 1 L1 buckets never build centers. Phase 1 encoder frozen;
  limitation recorded.
- Zero-flow: `eta=0` and all-zero curvature return Phase 1 labels bitwise.
- Target arrays unchanged; L2/L3 not touched.

## Evidence

- `PAIRSWAP_PRIOR.json` / `.md`; `PROTOCOL_SHA256.txt`.
- Full tree tests: **71 passed**; new module tests: **7 passed**.
- No Stage2/SID/Stage3/Stage4/R2/replay/training/tuning.
