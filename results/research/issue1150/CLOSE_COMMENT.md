## Issue #1150 completed - `READOUT_PASS` (evidence repair; no training)

Corrected the v60b readout polarity and evidence chain:

| item | value |
|---|---:|
| first-minibatch non-absorbable ratio | **0.935578** |
| 1,024-valid-item non-absorbable ratio | **0.903233** |
| gate (`>=0.10`) | **PASS** |
| `P0 Delta` max (float64) | **9.18e-19** |
| L1 SID mismatches | **0 / 9,922** |
| model files | 4/4 identical to euclidean_5motif |
| tests | **12 passed** |

The previous `INERT_READOUT` was polarity-inverted: it compared
`1 - residual` against `>=0.10`. Both estimates are now persisted in the
authoritative `OFFLINE_CHECK.json`; the gate uses the first minibatch.
The checkpoint `d4b70223...` is the e470 Phase-1 checkpoint for SID
`221404d6...`, distinct from the 5d6f/`47f0ab77...` prefix checkpoint.
All `MODULE_CHECKS.json` hashes are recomputed from final files.

No Stage2/SID/Stage3/Stage4/R2 training, no Stage3 rerank, no tuning.
