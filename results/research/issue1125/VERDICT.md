# VERDICT - Issue #1125

**COMPLETED WITH NEGATIVE EXPERIMENT**

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| preflight | target SHA/digest/identity, graph, model, codebook | PASS | PREFLIGHT.json | PASS |
| Stage2 | single card, 1000 epochs, global 4096, seed 42 | 1000, world_size=1, 1024x4 | STAGE2_EVIDENCE.json | PASS |
| Stage2 metrics | collision/occupancy/binding | collision 0.045051; L1 253/148, L2 256/223, L3 256/125 | STAGE2_REPORT.md | PASS |
| Stage3 | single GPU, 150 epochs, beam 20, COUNT_ONLY | exact; count_only=true | TEST_FINAL.json | PASS |
| main full | `> 2136` positive; otherwise negative | `1,776` | STAGE3_RESULT.json | **FAIL (negative)** |
| L1 expectation | `> 11,604` | `9,716` | STAGE3_RESULT.json | **FAIL** |
| Stage2 changed | 0 after Stage3 | manifest exit 0, 45 files | STAGE2_MANIFEST_CHECK_FINAL.txt | PASS |
| scope | no Stage4/R2/replay/multi-seed | none | status/logs | PASS |

## Knowledge

- H2 (`v51b improves full/L1`) is **REFUTED** for this run; v51b improves over
  v50 but remains below Phase 1.
- H3 (remaining loss is layer-specific) remains **INCONCLUSIVE**; L1 first-loss
  is still 15,056 and no COUNT_ONLY zero-hit breakdown is available.
- No tuning, no repeat seed, no Stage4/R2/replay.

## Next direction

A layer-specific target / component-spectral term may be the next
non-parameter hypothesis; it must be pre-registered in a new first-stage Issue.
