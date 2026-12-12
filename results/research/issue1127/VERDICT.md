# VERDICT - Issue #1127

**COMPLETED WITH NEGATIVE EXPERIMENT**

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| preflight | target SHA/digest/identity, graph, model, codebook, beta mask | PASS | PREFLIGHT.json | PASS |
| Stage2 | single card, 1000 epochs, global 4096, seed 42 | 1000, 1024x4 | STAGE2_EVIDENCE.json | PASS |
| Stage2 metrics | collision/occupancy/binding | 0.0576497; L1 245/194, L2 254/341, L3 256/98 | STAGE2_REPORT.md | PASS |
| Stage3 | single GPU, 150 epochs, beam 20, COUNT_ONLY | exact; count_only=true | TEST_FINAL.json | PASS |
| main full | `> 2,136` positive | `1,957` | STAGE3_RESULT.json | **FAIL (negative)** |
| L1 expectation | `> 11,604` | `10,024` | STAGE3_RESULT.json | **FAIL** |
| Stage2 changed | 0 after Stage3 | manifest exit 0 | STAGE2_MANIFEST_CHECK_FINAL.txt | PASS |
| scope | no Stage4/R2/replay/multi-seed | none | status/logs | PASS |

## Knowledge
- H2 (`v52 improves over v51b/Phase 1`) is **REFUTED** for the primary
  full/L1 thresholds; v52 improves over v51b but remains below Phase 1.
- The L2|L1 ratio slightly worsened relative to v51b (0.2882 vs 0.2896), while
  L3|L2 worsened (0.8529 vs 0.8014).
- No tuning, no repeat seed, no Stage4/R2/replay.

## Next direction
A new non-parameter layer-specific target must be pre-registered; do not tune
beta/t/top-k/gain/layer weights.
