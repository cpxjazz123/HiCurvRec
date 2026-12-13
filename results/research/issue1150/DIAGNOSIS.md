# Issue #1150 diagnosis - polarity inversion, stale hashes, precision

## Failures

- #1149 inverted the readout gate: it required *absorbability* >=0.10 and thus
  marked a 90.3% non-absorbable target as inert. The correct gate is
  **non-absorbable ratio >=0.10**.
- The first-minibatch estimate driving `inert` was not persisted; two precheck
  JSONs disagreed.
- Two `MODULE_CHECKS.json` SHAs were stale; 12 tests existed but the log claimed
  9.
- Float32 projection degraded `P0Delta` to 8.77e-10.

## Hypotheses

| id | explanation | status |
|---|---|---|
| H1 | The `INERT_READOUT` conclusion was a polarity bug, not a mechanism failure. | SUPPORTED: non-absorbable first=0.935578, 1024=0.903233; both >=0.10 |
| H2 | Float64 projection restores P0 precision. | SUPPORTED: zero-mode max 9.18e-19 |
| H3 | The 12-test/hash mismatch is bookkeeping. | SUPPORTED: 12 passed; all hashes recomputed |
| H4 | Future Stage-2 recall improves. | UNTESTED (training forbidden) |

## Result

v60c is **not inert** under the corrected gate: the readout cannot absorb the
target (non-absorbable >=0.10). No training is run.
